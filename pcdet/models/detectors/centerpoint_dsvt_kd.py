"""ONCE Teacher -> DSVT Student BEV feature distillation detector.

This detector inherits the CenterPoint training/eval flow and adds:
  * an extra, frozen teacher branch built from the configs in
    ``MODEL.TEACHER`` (e.g. an ONCE-pretrained VoxelResBackBone8x +
    BaseBEVBackbone trunk).
  * a BEV alignment module (1x1 Conv on each side) plus a feature-space KD
    loss, controlled by ``MODEL.KD``.

The teacher's input voxels must already be produced by the data processor
``transform_points_to_teacher_voxels`` and collated as
``teacher_voxels`` / ``teacher_voxel_coords`` / ``teacher_voxel_num_points``.

At eval / inference time the teacher branch is completely bypassed.
"""

import os
import numpy as np
import torch
import torch.nn as nn

from .centerpoint import CenterPoint
from .. import backbones_2d, backbones_3d
from ..backbones_2d import map_to_bev
from ..backbones_3d import vfe
from ..kd import BEVAlignModule, build_kd_loss


TEACHER_MODULE_NAMES = (
    'teacher_vfe',
    'teacher_backbone_3d',
    'teacher_map_to_bev',
    'teacher_backbone_2d',
)


class CenterPointDSVTKD(CenterPoint):
    """CenterPoint detector wired up with an ONCE teacher BEV KD branch."""

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        kd_cfg = model_cfg.get('KD', None)
        self.kd_enabled = bool(kd_cfg is not None and kd_cfg.get('ENABLED', False))
        self.kd_cfg = kd_cfg

        if not self.kd_enabled:
            return

        teacher_cfg = model_cfg.get('TEACHER', None)
        assert teacher_cfg is not None, '`MODEL.TEACHER` config is required when MODEL.KD.ENABLED=True'

        self._build_teacher_branch(teacher_cfg, kd_cfg)
        self._build_kd_modules(kd_cfg)
        self._load_teacher_checkpoint(kd_cfg.get('TEACHER_CKPT', None))
        self._freeze_teacher()

    # ------------------------------------------------------------------
    # Teacher branch construction
    # ------------------------------------------------------------------
    def _build_teacher_branch(self, teacher_cfg, kd_cfg):
        teacher_voxel_size = list(kd_cfg.get('TEACHER_VOXEL_SIZE', [0.2, 0.2, 0.125]))
        point_cloud_range = np.array(
            kd_cfg.get('TEACHER_POINT_CLOUD_RANGE', self.dataset.point_cloud_range),
            dtype=np.float32,
        )
        grid_size = np.round(
            (point_cloud_range[3:6] - point_cloud_range[0:3]) / np.array(teacher_voxel_size)
        ).astype(np.int64)
        num_raw_features = self.dataset.point_feature_encoder.num_point_features

        self.teacher_voxel_size = teacher_voxel_size
        self.teacher_grid_size = grid_size
        self.teacher_point_cloud_range = point_cloud_range

        teacher_vfe = vfe.__all__[teacher_cfg.VFE.NAME](
            model_cfg=teacher_cfg.VFE,
            num_point_features=num_raw_features,
            point_cloud_range=point_cloud_range,
            voxel_size=teacher_voxel_size,
            grid_size=grid_size,
            depth_downsample_factor=None,
        )

        teacher_backbone_3d = backbones_3d.__all__[teacher_cfg.BACKBONE_3D.NAME](
            model_cfg=teacher_cfg.BACKBONE_3D,
            input_channels=teacher_vfe.get_output_feature_dim(),
            grid_size=grid_size,
            voxel_size=teacher_voxel_size,
            point_cloud_range=point_cloud_range,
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

    def _build_kd_modules(self, kd_cfg):
        student_bev_channels = self.backbone_2d.num_bev_features
        feature_dim = int(kd_cfg.get('FEATURE_DIM', 256))
        align_target = kd_cfg.get('ALIGN_TARGET', 'student')
        align_cfg = kd_cfg.get('ALIGN', {}) or {}

        self.kd_align = BEVAlignModule(
            student_channels=student_bev_channels,
            teacher_channels=self.teacher_bev_channels,
            feature_dim=feature_dim,
            align_target=align_target,
            use_norm=bool(align_cfg.get('USE_NORM', True)),
            use_relu=bool(align_cfg.get('USE_RELU', False)),
            interp_mode=align_cfg.get('INTERP_MODE', 'bilinear'),
            freeze_teacher_proj=bool(align_cfg.get('FREEZE_TEACHER_PROJ', True)),
        )
        self.kd_loss = build_kd_loss(kd_cfg.get('LOSS', None))
        self.kd_loss_weight = float(kd_cfg.get('LOSS_WEIGHT', 0.5))
        # Linear warmup of the KD weight: factor ramps from 0 -> 1 over the first
        # LOSS_WEIGHT_WARMUP_EPOCHS epochs (alias: WARMUP_EPOCHS).  Set to 0 to disable.
        self.kd_loss_warmup_epochs = float(
            kd_cfg.get('LOSS_WEIGHT_WARMUP_EPOCHS', kd_cfg.get('WARMUP_EPOCHS', 0))
        )
        self.kd_feature_dim = feature_dim

    def _kd_warmup_factor(self, batch_dict):
        """Linear warmup factor in [0, 1] based on training progress."""
        if self.kd_loss_warmup_epochs <= 0:
            return 1.0
        cur_epoch = batch_dict.get('cur_epoch', None)
        if cur_epoch is None:
            return 1.0
        cur_iter = batch_dict.get('cur_iter_in_epoch', 0)
        total_iter = batch_dict.get('total_iters_per_epoch', 0)
        progress_epoch = float(cur_epoch) + (float(cur_iter) / max(float(total_iter), 1.0))
        factor = progress_epoch / self.kd_loss_warmup_epochs
        if factor < 0.0:
            factor = 0.0
        if factor > 1.0:
            factor = 1.0
        return float(factor)

    # ------------------------------------------------------------------
    # Teacher checkpoint loading and freezing
    # ------------------------------------------------------------------
    def _gather_teacher_state_dict(self):
        state = {}
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is None:
                continue
            sub_prefix = name.replace('teacher_', '')
            for k, v in mod.state_dict().items():
                state[f'{sub_prefix}.{k}'] = v
        return state

    def _load_teacher_checkpoint(self, ckpt_path):
        if ckpt_path is None or not str(ckpt_path):
            print('[CenterPointDSVTKD] TEACHER_CKPT not provided, teacher weights remain randomly initialised.')
            return
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f'Teacher checkpoint not found: {ckpt_path}')

        ckpt = torch.load(ckpt_path, map_location='cpu')
        if isinstance(ckpt, dict) and 'model_state' in ckpt:
            disk_state = ckpt['model_state']
        else:
            disk_state = ckpt

        # Remap "backbone_3d.*" -> "backbone_3d.*" inside each sub-module by stripping the
        # top-level "backbone_3d." / "backbone_2d." prefix.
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

        loaded_counts = {}
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is None or len(remapped[name]) == 0:
                continue
            local_state = mod.state_dict()
            new_state = self._adapt_spconv_weights(mod, local_state, remapped[name])
            missing = local_state.keys() - new_state.keys()
            unexpected = new_state.keys() - local_state.keys()
            mod.load_state_dict(new_state, strict=False)
            loaded_counts[name] = (len(new_state), len(local_state), len(missing), len(unexpected))

        print('[CenterPointDSVTKD] Loaded teacher checkpoint from:', ckpt_path)
        for name, (loaded, total, miss, unex) in loaded_counts.items():
            print(f'  {name}: loaded {loaded}/{total} tensors (missing={miss}, unexpected={unex})')

    @staticmethod
    def _adapt_spconv_weights(module, local_state, disk_state):
        """Adapt spconv weight layout differences (out, k1, k2, k3, in) vs.
        (k1, k2, k3, in, out) so checkpoints saved by older spconv versions
        still load cleanly.
        """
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
                # try transpose last two dims first (k1,k2,k3,c_in,c_out) <-> (k1,k2,k3,c_out,c_in)
                v_t = v.transpose(-1, -2).contiguous()
                if v_t.shape == target_shape:
                    new_state[k] = v_t
                    continue
                # try permute (out, k1, k2, k3, in) -> (k1, k2, k3, in, out)
                v_p = v.permute(1, 2, 3, 4, 0).contiguous()
                if v_p.shape == target_shape:
                    new_state[k] = v_p
                    continue
            # last resort: drop if shape mismatched.
        return new_state

    def _freeze_teacher(self):
        for name in TEACHER_MODULE_NAMES:
            mod = getattr(self, name, None)
            if mod is None:
                continue
            for p in mod.parameters():
                p.requires_grad = False
            mod.eval()

    def train(self, mode=True):
        super().train(mode)
        if getattr(self, 'kd_enabled', False):
            # Keep teacher always in eval mode (BN running stats frozen).
            for name in TEACHER_MODULE_NAMES:
                mod = getattr(self, name, None)
                if mod is not None:
                    mod.eval()
        return self

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)

        if self.training:
            tb_dict = {}
            disp_dict = {}

            det_loss, det_tb, det_disp = self.get_training_loss()
            tb_dict.update(det_tb)
            disp_dict.update(det_disp)
            total_loss = det_loss

            # Explicit names for logging / tqdm / tensorboard (debugging KD weight).
            tb_dict['det_loss'] = float(det_loss.item())
            tb_dict['loss_det'] = float(det_loss.item())
            disp_dict['det_loss'] = float(det_loss.item())

            kd_ready = (
                self.kd_enabled
                and ('teacher_voxels' in batch_dict)
                and ('spatial_features_2d' in batch_dict)
            )
            if kd_ready:
                teacher_feat = self._forward_teacher(batch_dict)
                student_proj, teacher_proj = self.kd_align(
                    batch_dict['spatial_features_2d'], teacher_feat,
                )
                loss_kwargs = {}
                if isinstance(self.kd_loss, torch.nn.Module) and self.kd_loss.__class__.__name__ == 'FGMaskMSEFeatureLoss':
                    loss_kwargs['gt_boxes'] = batch_dict.get('gt_boxes', None)
                    loss_kwargs['point_cloud_range'] = self.dataset.point_cloud_range
                kd_loss = self.kd_loss(student_proj, teacher_proj, **loss_kwargs)
                warmup_factor = self._kd_warmup_factor(batch_dict)
                effective_weight = self.kd_loss_weight * warmup_factor
                total_loss = total_loss + effective_weight * kd_loss
                kd_raw = float(kd_loss.item())
                kd_w = float(effective_weight * kd_loss.item())
                tb_dict['kd_loss'] = kd_raw
                tb_dict['loss_kd'] = kd_raw
                tb_dict['loss_kd_weighted'] = kd_w
                tb_dict['kd_warmup'] = float(warmup_factor)
                tb_dict['kd_effective_weight'] = float(effective_weight)
                disp_dict['kd_loss'] = kd_raw
                disp_dict['kd_w'] = kd_w
                disp_dict['kd'] = kd_raw  # backward compat for old configs / habits

            tb_dict['loss_total'] = float(total_loss.item())
            return {'loss': total_loss}, tb_dict, disp_dict

        # eval / inference path -- teacher entirely skipped
        pred_dicts, recall_dicts = self.post_processing(batch_dict)
        return pred_dicts, recall_dicts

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
        teacher_dict = self.teacher_backbone_2d(teacher_dict)
        return teacher_dict['spatial_features_2d']

    # ------------------------------------------------------------------
    # Checkpoint helpers -- teacher is always re-loaded from disk after
    # any pretrained / resume load to keep its frozen weights consistent.
    # ------------------------------------------------------------------
    def load_params_from_file(self, filename, logger, to_cpu=False, pre_trained_path=None):
        super().load_params_from_file(filename, logger, to_cpu=to_cpu, pre_trained_path=pre_trained_path)
        if self.kd_enabled and self.kd_cfg.get('RELOAD_TEACHER_AFTER_LOAD', True):
            self._load_teacher_checkpoint(self.kd_cfg.get('TEACHER_CKPT', None))
            self._freeze_teacher()

    def load_params_with_optimizer(self, filename, to_cpu=False, optimizer=None, logger=None):
        it, epoch = super().load_params_with_optimizer(
            filename, to_cpu=to_cpu, optimizer=optimizer, logger=logger,
        )
        if self.kd_enabled and self.kd_cfg.get('RELOAD_TEACHER_AFTER_LOAD', True):
            self._load_teacher_checkpoint(self.kd_cfg.get('TEACHER_CKPT', None))
            self._freeze_teacher()
        return it, epoch
