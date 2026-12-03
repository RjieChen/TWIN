"""HMDSNetLateFusion：可联合训练的双主干 + 仅最终 BEV Late Fusion（concat + 1×1）。

- 历史支：与 ONCE 一致的 Voxel CNN（模块名仍为 ``teacher_*`` 以便加载 ``once_1M_ckpt.pth``）。
- 现代支：CenterPoint + DSVT 学生路径（与 HMDSNet 相同 ``module_list``）。
- 融合：``BevLateConcatFusion``，在进入 ``dense_head`` 前替换 ``spatial_features_2d``。
- 等效学习率：历史支参数注册 **grad hook**，将梯度乘以 ``LLF.HISTORIC_GRAD_SCALE``（默认 0.1），
  在全局 ``OPTIMIZATION.LR`` / OneCycle 下等效于 ``base_lr × 0.1``，无需改 ``build_optimizer``。

数据管线与 HMDSNet 相同：需 ``transform_points_to_hmds_teacher_voxels`` 与 ``teacher_*`` batch 字段。
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn as nn

from .centerpoint import CenterPoint
from .. import backbones_2d, backbones_3d
from ..backbones_2d import map_to_bev
from ..backbones_3d import vfe
from ..fusion.bev_late_concat_fusion import BevLateConcatFusion

from .hmds_net import (
    TEACHER_MODULE_NAMES,
    HMDSNet,
    _init_teacher_bev_expand_duplicate,
    _init_teacher_bev_linear_project,
)


class HMDSNetLateFusion(CenterPoint):
    """Late Fusion 实验版：历史 CNN 与 DSVT 同时训练，仅 BEV 一层融合。"""

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        llf_cfg = model_cfg.get('LLF', None)
        assert llf_cfg is not None, 'MODEL.LLF config block is required for HMDSNetLateFusion'
        self.llf_cfg = llf_cfg
        self.use_historic_in_train = bool(llf_cfg.get('USE_HISTORIC_IN_TRAIN', True))
        self.use_historic_in_eval = bool(llf_cfg.get('USE_HISTORIC_IN_EVAL', self.use_historic_in_train))

        teacher_cfg = model_cfg.get('TEACHER', None)
        assert teacher_cfg is not None, 'MODEL.TEACHER config is required for HMDSNetLateFusion'

        self._build_historic_branch(teacher_cfg, llf_cfg)
        self._build_late_fusion(llf_cfg)
        self._load_historic_from_once(llf_cfg.get('TEACHER_CKPT', None))
        self._register_historic_grad_hooks()

        self._dense_head_idx = None
        for i, m in enumerate(self.module_list):
            if m is self.dense_head:
                self._dense_head_idx = i
                break
        assert self._dense_head_idx is not None, 'dense_head not found in module_list'

        self._llf_hc_shape_logged = False
        self._llf_logged_natural256 = False

    def _build_historic_branch(self, teacher_cfg, llf_cfg):
        teacher_voxel_size = list(llf_cfg.get('TEACHER_VOXEL_SIZE', [0.1, 0.1, 0.2]))
        if llf_cfg.get('TEACHER_POINT_CLOUD_RANGE', None) is not None:
            teacher_pc_range = np.array(llf_cfg.get('TEACHER_POINT_CLOUD_RANGE'), dtype=np.float32)
        else:
            teacher_pc_range = np.array(self.dataset.point_cloud_range, dtype=np.float32)
        grid_size = np.round(
            (teacher_pc_range[3:6] - teacher_pc_range[0:3]) / np.array(teacher_voxel_size)
        ).astype(np.int64)
        num_raw_features = self.dataset.point_feature_encoder.num_point_features

        self.teacher_voxel_size = teacher_voxel_size
        self.teacher_grid_size = grid_size
        self.teacher_point_cloud_range = teacher_pc_range

        print(
            f'[LLFNet][HistoricGrid] VOXEL_SIZE={teacher_voxel_size}, '
            f'grid(X,Y,Z)={tuple(int(x) for x in grid_size)}, pc_range={teacher_pc_range.tolist()}'
        )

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
        actual_in_cfg = llf_cfg.get('TEACHER_BEV_IN_CHANNELS', None)
        self.teacher_bev_expand = None
        if actual_in_cfg is not None:
            actual_in = int(actual_in_cfg)
            if actual_in == declared:
                pass
            elif 2 * actual_in == declared:
                self.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
                _init_teacher_bev_expand_duplicate(actual_in, declared, self.teacher_bev_expand)
                print(f'[LLFNet] historic BEV duplicate 1x1: {actual_in} -> {declared} (trainable)')
            elif actual_in != declared:
                self.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
                _init_teacher_bev_linear_project(self.teacher_bev_expand)
                print(f'[LLFNet] historic BEV linear 1x1: {actual_in} -> {declared} (trainable)')

    def _build_late_fusion(self, llf_cfg):
        student_ch = self.backbone_2d.num_bev_features
        use_bn = bool(llf_cfg.get('LATE_FUSION_USE_BN', False))
        branch_gn = bool(llf_cfg.get('LATE_FUSION_BRANCH_GN', True))
        branch_gn_modern = llf_cfg.get('LATE_FUSION_BRANCH_GN_MODERN', None)
        branch_gn_historic = llf_cfg.get('LATE_FUSION_BRANCH_GN_HISTORIC', None)
        if branch_gn_modern is not None:
            branch_gn_modern = bool(branch_gn_modern)
        if branch_gn_historic is not None:
            branch_gn_historic = bool(branch_gn_historic)
        fused_gn = bool(llf_cfg.get('LATE_FUSION_FUSED_GN', True))
        gn_groups = int(llf_cfg.get('LATE_FUSION_GN_GROUPS', 32))
        relu_after = bool(llf_cfg.get('LATE_FUSION_RELU_AFTER_FUSE', True))
        self.llf_fusion = BevLateConcatFusion(
            student_channels=student_ch,
            historic_channels=self.teacher_bev_channels,
            out_channels=student_ch,
            branch_gn=branch_gn,
            branch_gn_modern=branch_gn_modern,
            branch_gn_historic=branch_gn_historic,
            fused_gn=fused_gn,
            gn_groups_preferred=gn_groups,
            relu_after_fuse=relu_after,
            use_bn=use_bn,
        )
        bgm_disp = branch_gn if branch_gn_modern is None else branch_gn_modern
        bgh_disp = branch_gn if branch_gn_historic is None else branch_gn_historic
        print(
            f'[LLFNet] BevLateConcatFusion: branch_gn={branch_gn} (modern={bgm_disp}, historic={bgh_disp}), '
            f'fused_gn={fused_gn}, gn_groups_preferred={gn_groups}, relu_after_fuse={relu_after}, '
            f'legacy_bn_only={use_bn}'
        )

    def _register_historic_grad_hooks(self):
        scale = float(self.llf_cfg.get('HISTORIC_GRAD_SCALE', 0.1))
        if abs(scale - 1.0) < 1e-12:
            print('[LLFNet] HISTORIC_GRAD_SCALE=1.0 (historic branch uses same effective LR as student).')
            return

        if abs(scale) < 1e-12:
            print(
                '[LLFNet] HISTORIC_GRAD_SCALE=0: gradients on all `teacher_*` parameters are zeroed by hooks '
                '(historic CNN does not learn from the loss).'
            )

        def _make_hook(s):
            def _hook(grad):
                if grad is None:
                    return None
                return grad * s

            return _hook

        n_hooked = 0
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith('teacher_'):
                p.register_hook(_make_hook(scale))
                n_hooked += 1
        print(
            f'[LLFNet] Registered historic grad scale hook on {n_hooked} tensors '
            f'(HISTORIC_GRAD_SCALE={scale}; effective LR ≈ OPTIMIZATION.LR × {scale}).'
        )

    def _load_historic_from_once(self, ckpt_path):
        if ckpt_path is None or not str(ckpt_path):
            print('[LLFNet] TEACHER_CKPT not set; historic backbone weights are random.')
            return
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f'Historic checkpoint not found: {ckpt_path}')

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
            new_state = HMDSNet._adapt_spconv_weights(mod, local_state, remapped[name])
            mod.load_state_dict(new_state, strict=False)
            missing = local_state.keys() - new_state.keys()
            unexpected = new_state.keys() - local_state.keys()
            loaded_counts[name] = (len(new_state), len(local_state), len(missing), len(unexpected))

        sep = '=' * 78
        print(sep)
        print('[LLFNet][HistoricLoad] checkpoint:', ckpt_path)
        print(
            f'[LLFNet][HistoricLoad] disk tensors: backbone_3d={n_disk_bb3}, backbone_2d={n_disk_bb2}'
        )
        for name, (loaded, total, miss, unex) in loaded_counts.items():
            print(f'[LLFNet][HistoricLoad] {name}: applied {loaded}/{total} (missing={miss}, unexpected={unex})')

        bb3_keys = ('conv_input.0.weight', 'conv_out.0.weight')
        bb2_keys = ('blocks.0.1.weight',)
        mod3 = self.teacher_backbone_3d
        mod2 = self.teacher_backbone_2d
        rem3 = remapped['teacher_backbone_3d']
        rem2 = remapped['teacher_backbone_2d']

        all_bb_ok = True
        adapted3 = HMDSNet._adapt_spconv_weights(mod3, mod3.state_dict(), rem3)
        for key in bb3_keys:
            if key not in adapted3:
                all_bb_ok = False
                continue
            ok, msg = HMDSNet._tensor_allclose(mod3.state_dict()[key], adapted3[key])
            print(f'[LLFNet][HistoricLoad] backbone_3d {"VERIFIED" if ok else "MISMATCH"}: `{key}` ({msg})')
            all_bb_ok = all_bb_ok and ok

        adapted2 = HMDSNet._adapt_spconv_weights(mod2, mod2.state_dict(), rem2)
        for key in bb2_keys:
            if key not in adapted2:
                all_bb_ok = False
                continue
            ok, msg = HMDSNet._tensor_allclose(mod2.state_dict()[key], adapted2[key])
            w = mod2.state_dict()[key]
            print(
                f'[LLFNet][HistoricLoad] backbone_2d {"VERIFIED" if ok else "MISMATCH"}: `{key}` ({msg}) '
                f'in_ch={w.shape[1]}'
            )
            all_bb_ok = all_bb_ok and ok

        if all_bb_ok and n_disk_bb3 > 0 and n_disk_bb2 > 0:
            print('[LLFNet][HistoricLoad] SUMMARY: LLFNet_HISTORIC_BACKBONE_LOAD_OK')
        print(sep)

    @staticmethod
    def _checkpoint_has_historic_params(filename):
        if filename is None or not os.path.isfile(filename):
            return False
        ckpt = torch.load(filename, map_location='cpu')
        disk_state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
        return any(str(k).startswith('teacher_') for k in disk_state.keys())

    def _maybe_reload_historic_after_checkpoint(self, filename):
        if not self.llf_cfg.get('RELOAD_HISTORIC_FROM_ONCE', True):
            return
        if self._checkpoint_has_historic_params(filename):
            print(
                '[LLFNet][HistoricLoad] detector checkpoint contains teacher_* params; '
                'skip ONCE reload to keep trained historic weights.'
            )
            return
        self._load_historic_from_once(self.llf_cfg.get('TEACHER_CKPT', None))

    def train(self, mode=True):
        """不强制历史支 eval；BN 随训练更新。"""
        super(HMDSNetLateFusion, self).train(mode)
        return self

    def _forward_historic_bev(self, batch_dict):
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
        if bool(self.llf_cfg.get('LOG_HISTORIC_HEIGHTCOMP_CHANNELS_ONCE', True)) and not self._llf_hc_shape_logged:
            print(
                f'[LLFNet][HistoricBEV] HeightCompression: C*D_Z={sf.shape[1]}, HxW={tuple(sf.shape[2:])}'
            )
            self._llf_hc_shape_logged = True
        if (
            self.teacher_bev_expand is None
            and sf.shape[1] == self.teacher_map_to_bev.num_bev_features
            and not self._llf_logged_natural256
        ):
            print('[LLFNet][HistoricBEV] LLFNet_HISTORIC_HEIGHTCOMP_NATURAL_256_OK')
            self._llf_logged_natural256 = True
        if self.teacher_bev_expand is not None:
            if sf.shape[1] != self.teacher_bev_expand.in_channels:
                raise RuntimeError(
                    f'HeightCompression {sf.shape[1]} ch vs expand expects {self.teacher_bev_expand.in_channels}'
                )
            teacher_dict['spatial_features'] = self.teacher_bev_expand(sf)
        else:
            if sf.shape[1] != self.teacher_map_to_bev.num_bev_features:
                raise RuntimeError(
                    f'HeightCompression {sf.shape[1]} != {self.teacher_map_to_bev.num_bev_features}; '
                    f'set LLF.TEACHER_BEV_IN_CHANNELS if needed.'
                )
        teacher_dict = self.teacher_backbone_2d(teacher_dict)
        return teacher_dict['spatial_features_2d']

    def forward(self, batch_dict):
        head_i = self._dense_head_idx
        for cur_module in self.module_list[:head_i]:
            batch_dict = cur_module(batch_dict)

        use_hist = (
            (self.use_historic_in_train if self.training else self.use_historic_in_eval)
            and ('teacher_voxels' in batch_dict)
        )
        if use_hist:
            hist_bev = self._forward_historic_bev(batch_dict)
            batch_dict['spatial_features_2d'] = self.llf_fusion(
                batch_dict['spatial_features_2d'], hist_bev,
            )
        else:
            batch_dict['spatial_features_2d'] = self.llf_fusion(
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
        from .detector3d_template import Detector3DTemplate

        Detector3DTemplate.load_params_from_file(self, filename, logger, to_cpu=to_cpu, pre_trained_path=pre_trained_path)
        self._maybe_reload_historic_after_checkpoint(filename)

    def load_params_with_optimizer(self, filename, to_cpu=False, optimizer=None, logger=None):
        from .detector3d_template import Detector3DTemplate

        it, epoch = Detector3DTemplate.load_params_with_optimizer(
            self, filename, to_cpu=to_cpu, optimizer=optimizer, logger=logger,
        )
        self._maybe_reload_historic_after_checkpoint(filename)
        return it, epoch
