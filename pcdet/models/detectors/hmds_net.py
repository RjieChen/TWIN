"""HMDS-Net: Historic–Modern Dual-Stream detector (frozen ONCE PV-style trunk + DSVT student + SARGF).

Teacher BEV voxels are produced in the dataloader via
``transform_points_to_hmds_teacher_voxels`` (GME + mechanical voxel size).
At inference, the teacher branch is skipped and fusion falls back to the
student path only.

ONCE ``once_1M_ckpt`` (AD-PT 预训练) 与体素相关的**硬约定**（勿随意改 Teacher 体素步长）：
  - ``TEACHER_VOXEL_SIZE`` 应与 ONCE 数据管线一致：``[0.1, 0.1, 0.2]``（见 ``once_ad-pt_ps_large.yaml``）。
  - ``VoxelResBackBone8x`` + ``HeightCompression``：当 Z 向体素格数 ``grid_size[2] >= 40``（即
    ``round((z_max-z_min)/0.2) >= 40``，例如 ``Δz=8``）时，``encoded`` 的 dense 深度为 2，
    展平后 ``128*2=256``，与 ``BaseBEVBackbone`` 首层 ``in_channels=256`` 一致，**无需**
    ``TEACHER_BEV_IN_CHANNELS`` 桥接层。
  - 若缩小 ``Δz`` 使 ``grid_size[2] < 40``，会得到 ``D=1``（仅 128 通道）或其它形状，需 duplicate/线性适配。
  - 全图 ``POINT_CLOUD_RANGE`` 可与 ONCE 训练集不同（如 tjsens FOV）；仅要求上述体素步长与 Z bin 数满足 ckpt 的通道几何。
"""

import os

import numpy as np
import torch
import torch.nn as nn

from .centerpoint import CenterPoint
from .. import backbones_2d, backbones_3d
from ..backbones_2d import map_to_bev
from ..backbones_3d import vfe
from ..fusion.density_aware_fusion import SpatiallyAdaptiveResidualGatedFusion


TEACHER_MODULE_NAMES = (
    'teacher_vfe',
    'teacher_backbone_3d',
    'teacher_map_to_bev',
    'teacher_backbone_2d',
)


def _init_teacher_bev_expand_duplicate(in_ch: int, out_ch: int, conv: nn.Conv2d) -> None:
    """Stack two copies of the same 128-D signal so a 256-D ONCE BaseBEVBackbone still receives compatible scale.

    ONCE ``once_1M_ckpt.pth`` expects ``backbone_2d`` first Conv2d in_channels=256 (see weight shape (128,256,3,3)).
    When HeightCompression yields ``in_ch == 128`` (Z_dense=1), this 1x1 has no pretrained weights and stays frozen.
    """
    assert out_ch == 2 * in_ch, f'duplicate init requires out_ch=2*in_ch, got {in_ch} -> {out_ch}'
    with torch.no_grad():
        w = torch.zeros(out_ch, in_ch, 1, 1)
        for i in range(in_ch):
            w[i, i, 0, 0] = 1.0
            w[i + in_ch, i, 0, 0] = 1.0
        conv.weight.copy_(w)


def _init_teacher_bev_linear_project(conv: nn.Conv2d) -> None:
    """1x1 projection when ``C*D_Z`` is neither 256 nor half of 256; weights not from ONCE ckpt."""
    nn.init.kaiming_uniform_(conv.weight, a=(5.0 ** 0.5))


class HMDSNet(CenterPoint):
    def _log_teacher_once_bev_geometry(self, teacher_cfg, hmds_cfg, grid_size, teacher_voxel_size):
        """Explain ONCE VoxelResBackBone8x + HeightCompression flat dim vs Z voxel count (see module docstring)."""
        bb_name = getattr(teacher_cfg.BACKBONE_3D, 'NAME', '')
        vs = np.asarray(teacher_voxel_size, dtype=np.float64)
        gz = int(grid_size[2]) if len(grid_size) > 2 else -1
        dz_m = float(self.teacher_point_cloud_range[5] - self.teacher_point_cloud_range[2])
        print(
            f'[HMDSNet][TeacherGrid] BACKBONE_3D={bb_name}, VOXEL_SIZE={teacher_voxel_size}, '
            f'grid(X,Y,Z)={tuple(int(x) for x in grid_size)}, Δz={dz_m:.3f}m'
        )
        if bb_name != 'VoxelResBackBone8x':
            return
        if abs(vs[2] - 0.2) > 1e-6:
            print(
                f'[HMDSNet][TeacherGrid] NOTE: ONCE AD-PT 常用 vz_z=0.2；当前 vz_z={vs[2]}，'
                f'HeightCompression 通道几何可能与 once_1M_ckpt 不一致。'
            )
            return
        if gz < 40:
            print(
                f'[HMDSNet][TeacherGrid] WARN: Z bins grid_size[2]={gz} < 40（vz_z=0.2 时 VoxelResBackBone8x 通常需要 '
                f'>=40 才得到 HeightCompression flat=256）。请增大 Z 向 POINT_CLOUD_RANGE 或设 TEACHER_BEV_IN_CHANNELS。'
            )
        else:
            print(
                '[HMDSNet][TeacherGrid] ONCE-style: grid_size[2]>=40 with vz_z=0.2 → expect HeightCompression '
                'C*D_Z=256 (no TEACHER_BEV_IN_CHANNELS needed).'
            )
        if hmds_cfg.get('TEACHER_BEV_IN_CHANNELS', None) is not None and gz >= 40:
            print(
                '[HMDSNet][TeacherGrid] NOTE: TEACHER_BEV_IN_CHANNELS is set though Z bins suggest native 256; '
                'bridge still used — remove key if you want pure ckpt geometry.'
            )

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        hmds_cfg = model_cfg.get('HMDS', None)
        assert hmds_cfg is not None, 'MODEL.HMDS config block is required for HMDSNet'

        self.hmds_cfg = hmds_cfg
        self.use_teacher_in_train = bool(hmds_cfg.get('USE_TEACHER_IN_TRAIN', True))

        teacher_cfg = model_cfg.get('TEACHER', None)
        assert teacher_cfg is not None, 'MODEL.TEACHER config is required for HMDSNet'

        self._build_teacher_branch(teacher_cfg, hmds_cfg)
        self._build_fusion(hmds_cfg)
        self._load_teacher_checkpoint(hmds_cfg.get('TEACHER_CKPT', None))
        self._freeze_teacher()

        self._dense_head_idx = None
        for i, m in enumerate(self.module_list):
            if m is self.dense_head:
                self._dense_head_idx = i
                break
        assert self._dense_head_idx is not None, 'dense_head not found in module_list'

        self._hmds_hc_shape_logged = False
        self._hmds_logged_natural256 = False

    def _build_teacher_branch(self, teacher_cfg, hmds_cfg):
        # ``TEACHER_BEV_IN_CHANNELS``: actual ``HeightCompression`` flat dim (C * Z_dense).  When it is 128 but
        # ``MAP_TO_BEV.NUM_BEV_FEATURES`` is 256 (ONCE ckpt), a frozen 1x1 duplicate-expand bridges the gap.
        teacher_voxel_size = list(hmds_cfg.get('TEACHER_VOXEL_SIZE', [0.1, 0.1, 0.2]))
        if hmds_cfg.get('TEACHER_POINT_CLOUD_RANGE', None) is not None:
            teacher_pc_range = np.array(hmds_cfg.get('TEACHER_POINT_CLOUD_RANGE'), dtype=np.float32)
        else:
            teacher_pc_range = np.array(self.dataset.point_cloud_range, dtype=np.float32)
        grid_size = np.round(
            (teacher_pc_range[3:6] - teacher_pc_range[0:3]) / np.array(teacher_voxel_size)
        ).astype(np.int64)
        num_raw_features = self.dataset.point_feature_encoder.num_point_features

        self.teacher_voxel_size = teacher_voxel_size
        self.teacher_grid_size = grid_size
        self.teacher_point_cloud_range = teacher_pc_range
        self._log_teacher_once_bev_geometry(teacher_cfg, hmds_cfg, grid_size, teacher_voxel_size)

        teacher_vfe = vfe.__all__[teacher_cfg.VFE.NAME](
            model_cfg=teacher_cfg.VFE,
            num_point_features=num_raw_features,
            point_cloud_range=teacher_pc_range,
            voxel_size=teacher_voxel_size,
            grid_size=grid_size,
            depth_downsample_factor=None,
        )

        teacher_backbone_3d = backbones_3d.__all__[teacher_cfg.BACKBONE_3D.NAME](
            model_cfg=teacher_cfg.BACKBONE_3D,
            input_channels=teacher_vfe.get_output_feature_dim(),
            grid_size=grid_size,
            voxel_size=teacher_voxel_size,
            point_cloud_range=teacher_pc_range,
        )

        teacher_map_to_bev = map_to_bev.__all__[teacher_cfg.MAP_TO_BEV.NAME](
            model_cfg=teacher_cfg.MAP_TO_BEV,
            grid_size=grid_size,
        )

        teacher_backbone_2d = backbones_2d.__all__[teacher_cfg.BACKBONE_2D.NAME](
            model_cfg=teacher_cfg.BACKBONE_2D,
            input_channels=teacher_map_to_bev.num_bev_features,
        )

        self.teacher_vfe = teacher_vfe
        self.teacher_backbone_3d = teacher_backbone_3d
        self.teacher_map_to_bev = teacher_map_to_bev
        self.teacher_backbone_2d = teacher_backbone_2d
        self.teacher_bev_channels = teacher_backbone_2d.num_bev_features

        declared = int(teacher_map_to_bev.num_bev_features)
        actual_in_cfg = hmds_cfg.get('TEACHER_BEV_IN_CHANNELS', None)
        self.teacher_bev_expand = None
        if actual_in_cfg is not None:
            actual_in = int(actual_in_cfg)
            if actual_in == declared:
                pass
            elif 2 * actual_in == declared:
                self.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
                _init_teacher_bev_expand_duplicate(actual_in, declared, self.teacher_bev_expand)
                print(
                    f'[HMDSNet] Teacher BEV frozen duplicate 1x1: {actual_in} -> {declared} '
                    f'(not in ONCE ckpt).'
                )
            elif actual_in != declared:
                self.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
                _init_teacher_bev_linear_project(self.teacher_bev_expand)
                print(
                    f'[HMDSNet] Teacher BEV frozen linear 1x1: {actual_in} -> {declared} '
                    f'(HeightCompression C*D_Z={actual_in}; not in ONCE ckpt).'
                )

    def _build_fusion(self, hmds_cfg):
        student_bev_channels = self.backbone_2d.num_bev_features
        fusion_dim = int(hmds_cfg.get('FUSION_DIM', 256))
        use_norm = bool(hmds_cfg.get('FUSION_PROJ_USE_NORM', False))
        self.hmds_fusion = SpatiallyAdaptiveResidualGatedFusion(
            student_channels=student_bev_channels,
            teacher_channels=self.teacher_bev_channels,
            fusion_dim=fusion_dim,
            use_norm_on_proj=use_norm,
        )

    @staticmethod
    def _adapt_spconv_weights(module, local_state, disk_state):
        from ...utils.spconv_utils import find_all_spconv_keys

        spconv_keys = find_all_spconv_keys(module)
        new_state = {}
        for k, v in disk_state.items():
            if k not in local_state:
                continue
            target_shape = local_state[k].shape
            if v.shape == target_shape:
                new_state[k] = v
                continue
            if k in spconv_keys and v.dim() == 5:
                v_t = v.transpose(-1, -2).contiguous()
                if v_t.shape == target_shape:
                    new_state[k] = v_t
                    continue
                v_p = v.permute(1, 2, 3, 4, 0).contiguous()
                if v_p.shape == target_shape:
                    new_state[k] = v_p
                    continue
        return new_state

    @staticmethod
    def _tensor_allclose(a, b, rtol=1e-4, atol=1e-5):
        if a.shape != b.shape:
            return False, f'shape {tuple(a.shape)} vs {tuple(b.shape)}'
        if not torch.allclose(a.float().cpu(), b.float().cpu(), rtol=rtol, atol=atol):
            return False, 'values differ (max abs err may be large)'
        return True, 'ok'

    def _load_teacher_checkpoint(self, ckpt_path):
        if ckpt_path is None or not str(ckpt_path):
            print('[HMDSNet] TEACHER_CKPT not set; teacher backbone weights are random.')
            return
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f'Teacher checkpoint not found: {ckpt_path}')

        ckpt = torch.load(ckpt_path, map_location='cpu')
        disk_state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt

        remapped = {name: {} for name in TEACHER_MODULE_NAMES}
        for k, v in disk_state.items():
            if k.startswith('backbone_3d.'):
                remapped['teacher_backbone_3d'][k[len('backbone_3d.'):]] = v
            elif k.startswith('backbone_2d.'):
                remapped['teacher_backbone_2d'][k[len('backbone_2d.'):]] = v
            elif k.startswith('vfe.'):
                remapped['teacher_vfe'][k[len('vfe.'):]] = v
            elif k.startswith('map_to_bev.'):
                remapped['teacher_map_to_bev'][k[len('map_to_bev.'):]] = v

        n_disk_bb3 = sum(1 for k in disk_state if k.startswith('backbone_3d.'))
        n_disk_bb2 = sum(1 for k in disk_state if k.startswith('backbone_2d.'))

        loaded_counts = {}
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is None or len(remapped[name]) == 0:
                continue
            local_state = mod.state_dict()
            new_state = self._adapt_spconv_weights(mod, local_state, remapped[name])
            mod.load_state_dict(new_state, strict=False)
            missing = local_state.keys() - new_state.keys()
            unexpected = new_state.keys() - local_state.keys()
            loaded_counts[name] = (len(new_state), len(local_state), len(missing), len(unexpected))

        sep = '=' * 78
        print(sep)
        print('[HMDSNet][TeacherLoad] Teacher checkpoint:', ckpt_path)
        print(
            f'[HMDSNet][TeacherLoad] disk tensors: backbone_3d={n_disk_bb3}, backbone_2d={n_disk_bb2} '
            f'(ckpt keys with these prefixes)'
        )
        print(f'[HMDSNet][TeacherLoad] teacher voxel_size (model grid): {getattr(self, "teacher_voxel_size", None)}')
        print(
            f'[HMDSNet][TeacherLoad] teacher POINT_CLOUD_RANGE (HMDS.TEACHER_POINT_CLOUD_RANGE): '
            f'{getattr(self, "teacher_point_cloud_range", None)}'
        )
        if getattr(self, 'teacher_bev_expand', None) is not None:
            print(
                '[HMDSNet][TeacherLoad] NOTE: frozen 1x1 teacher BEV adapter is active '
                '(HeightCompression flat C*D_Z != 256; adapter not in ONCE ckpt).'
            )

        for name, (loaded, total, miss, unex) in loaded_counts.items():
            print(f'[HMDSNet][TeacherLoad] {name}: applied {loaded}/{total} tensors from ckpt (missing={miss}, unexpected={unex})')

        # --- 关键层：与经 remap/adapt 后的 checkpoint 张量对齐（日志可 grep VERIFIED / MISMATCH）---
        bb3_keys = ('conv_input.0.weight', 'conv_out.0.weight')
        bb2_keys = ('blocks.0.1.weight',)
        mod3 = self.teacher_backbone_3d
        mod2 = self.teacher_backbone_2d
        rem3 = remapped['teacher_backbone_3d']
        rem2 = remapped['teacher_backbone_2d']

        all_bb_ok = True
        adapted3 = self._adapt_spconv_weights(mod3, mod3.state_dict(), rem3)
        for key in bb3_keys:
            if key not in adapted3:
                print(f'[HMDSNet][TeacherLoad] backbone_3d key not in adapted ckpt state: {key}')
                all_bb_ok = False
                continue
            ok, msg = self._tensor_allclose(mod3.state_dict()[key], adapted3[key])
            tag = 'VERIFIED' if ok else 'MISMATCH'
            w = mod3.state_dict()[key]
            print(
                f'[HMDSNet][TeacherLoad] backbone_3d {tag}: `{key}` ({msg}), shape={tuple(w.shape)}'
            )
            all_bb_ok = all_bb_ok and ok

        adapted2 = self._adapt_spconv_weights(mod2, mod2.state_dict(), rem2)
        for key in bb2_keys:
            if key not in adapted2:
                print(f'[HMDSNet][TeacherLoad] backbone_2d key not in adapted ckpt state: {key}')
                all_bb_ok = False
                continue
            ok, msg = self._tensor_allclose(mod2.state_dict()[key], adapted2[key])
            tag = 'VERIFIED' if ok else 'MISMATCH'
            w = mod2.state_dict()[key]
            print(
                f'[HMDSNet][TeacherLoad] backbone_2d {tag}: `{key}` ({msg}), shape={tuple(w.shape)} '
                f'(Conv2d in_ch={w.shape[1]})'
            )
            all_bb_ok = all_bb_ok and ok

        if all_bb_ok and n_disk_bb3 > 0 and n_disk_bb2 > 0:
            print(
                '[HMDSNet][TeacherLoad] SUMMARY: HMDSNet_TEACHER_BACKBONE_LOAD_OK '
                '(backbone_3d + backbone_2d critical weights match checkpoint after remap)'
            )
        else:
            print(
                '[HMDSNet][TeacherLoad] SUMMARY: HMDSNet_TEACHER_BACKBONE_LOAD_CHECK_FAILED '
                '(see VERIFIED/MISMATCH lines above; training may be degraded)'
            )

        t3 = loaded_counts.get('teacher_backbone_3d')
        if t3 and t3[1] > 0 and t3[0] < int(0.85 * t3[1]):
            print('[HMDSNet][TeacherLoad] WARNING: teacher_backbone_3d many parameters not loaded from ckpt.')
        t2 = loaded_counts.get('teacher_backbone_2d')
        if t2 and t2[1] > 0 and t2[0] < int(0.85 * t2[1]):
            print('[HMDSNet][TeacherLoad] WARNING: teacher_backbone_2d many parameters not loaded from ckpt.')

        print(sep)

    def _freeze_teacher(self):
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is None:
                continue
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()
        if getattr(self, 'teacher_bev_expand', None) is not None:
            for p in self.teacher_bev_expand.parameters():
                p.requires_grad = False
            self.teacher_bev_expand.eval()

    def train(self, mode=True):
        super().train(mode)
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is not None:
                mod.eval()
        if getattr(self, 'teacher_bev_expand', None) is not None:
            self.teacher_bev_expand.eval()
        return self

    @torch.no_grad()
    def _forward_teacher(self, batch_dict):
        teacher_dict = {
            'batch_size': batch_dict['batch_size'],
            'voxels': batch_dict['teacher_voxels'],
            'voxel_coords': batch_dict['teacher_voxel_coords'],
            'voxel_num_points': batch_dict['teacher_voxel_num_points'],
            'use_lead_xyz': batch_dict.get('use_lead_xyz', True),
        }
        teacher_dict = self.teacher_vfe(teacher_dict)
        teacher_dict = self.teacher_backbone_3d(teacher_dict)
        teacher_dict = self.teacher_map_to_bev(teacher_dict)
        sf = teacher_dict['spatial_features']
        if bool(self.hmds_cfg.get('LOG_TEACHER_HEIGHTCOMP_CHANNELS_ONCE', True)) and not self._hmds_hc_shape_logged:
            print(
                f'[HMDSNet][TeacherBEV] HeightCompression output: flat_channels(C*D_Z)={sf.shape[1]}, '
                f'spatial HxW={tuple(sf.shape[2:])} (ONCE ckpt 2D 首层期望 in_ch={self.teacher_map_to_bev.num_bev_features})'
            )
            self._hmds_hc_shape_logged = True
        if (
            self.teacher_bev_expand is None
            and sf.shape[1] == self.teacher_map_to_bev.num_bev_features
            and not self._hmds_logged_natural256
        ):
            print(
                '[HMDSNet][TeacherBEV] HMDSNet_TEACHER_HEIGHTCOMP_NATURAL_256_OK '
                '(HeightCompression C*D_Z matches ONCE backbone_2d in_ch; no bridge)'
            )
            self._hmds_logged_natural256 = True
        if self.teacher_bev_expand is not None:
            if sf.shape[1] != self.teacher_bev_expand.in_channels:
                raise RuntimeError(
                    f'[HMDSNet] HeightCompression produced {sf.shape[1]} channels but teacher_bev_expand expects '
                    f'{self.teacher_bev_expand.in_channels}. Set HMDS.TEACHER_BEV_IN_CHANNELS to match flat C*D_Z, '
                    f'or remove expand when flat_channels already equals MAP_TO_BEV.NUM_BEV_FEATURES '
                    f'({self.teacher_map_to_bev.num_bev_features}).'
                )
            teacher_dict['spatial_features'] = self.teacher_bev_expand(sf)
        else:
            if sf.shape[1] != self.teacher_map_to_bev.num_bev_features:
                raise RuntimeError(
                    f'[HMDSNet] HeightCompression channels {sf.shape[1]} != TEACHER MAP NUM_BEV_FEATURES '
                    f'{self.teacher_map_to_bev.num_bev_features} and no frozen adapter is configured. '
                    f'Set HMDS.TEACHER_BEV_IN_CHANNELS to the observed flat dim (e.g. 384 for linear 1x1 ->256, '
                    f'or 128 when 2x duplicate ->256), or change TEACHER_VOXEL_SIZE / range so C*D_Z==256.'
                )
        teacher_dict = self.teacher_backbone_2d(teacher_dict)
        return teacher_dict['spatial_features_2d']

    def forward(self, batch_dict):
        head_i = self._dense_head_idx
        for cur_module in self.module_list[:head_i]:
            batch_dict = cur_module(batch_dict)

        use_fusion = (
            self.training
            and self.use_teacher_in_train
            and ('teacher_voxels' in batch_dict)
        )
        if use_fusion:
            teacher_bev = self._forward_teacher(batch_dict)
            batch_dict['spatial_features_2d'] = self.hmds_fusion(
                batch_dict['spatial_features_2d'], teacher_bev,
            )
        else:
            batch_dict['spatial_features_2d'] = self.hmds_fusion(
                batch_dict['spatial_features_2d'], None,
            )

        for cur_module in self.module_list[head_i:]:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            ret_dict = {'loss': loss}
            return ret_dict, tb_dict, disp_dict

        pred_dicts, recall_dicts = self.post_processing(batch_dict)
        return pred_dicts, recall_dicts

    def load_params_from_file(self, filename, logger, to_cpu=False, pre_trained_path=None):
        super().load_params_from_file(filename, logger, to_cpu=to_cpu, pre_trained_path=pre_trained_path)
        if self.hmds_cfg.get('RELOAD_TEACHER_AFTER_LOAD', True):
            self._load_teacher_checkpoint(self.hmds_cfg.get('TEACHER_CKPT', None))
            self._freeze_teacher()

    def load_params_with_optimizer(self, filename, to_cpu=False, optimizer=None, logger=None):
        it, epoch = super().load_params_with_optimizer(
            filename, to_cpu=to_cpu, optimizer=optimizer, logger=logger,
        )
        if self.hmds_cfg.get('RELOAD_TEACHER_AFTER_LOAD', True):
            self._load_teacher_checkpoint(self.hmds_cfg.get('TEACHER_CKPT', None))
            self._freeze_teacher()
        return it, epoch
