"""Configurable dual-branch detector for CNN/Transformer BEV fusion experiments."""

from __future__ import annotations

import torch

from .centerpoint import CenterPoint
from ..dual.branches.once_branch import build_once_branch, forward_once_bev
from ..dual.adapters.checkpoint_adapter import (
    checkpoint_has_prefix_params,
    load_once_checkpoint_into_teacher_modules,
)
from ..dual.fusion import (
    BevLateConcatFusion,
    BevMultiScaleConcatFusion,
    BevMultiScaleLevelGateFusion,
    BevMultiScaleSpatialGateFusion,
    BevMultiScaleSEFusion,
    BevMultiScaleResidualGateFusion,
)


class DualDetector(CenterPoint):
    """Dual-branch CenterPoint-style detector.

    First implementation target:
      - student branch: normal OpenPCDet module_list (DSVT config)
      - historic branch: ONCE-style VoxelResBackBone8x + BEV backbone
      - fusion: late BEV or multi-scale BEV before dense_head
    """

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

        dual_cfg = model_cfg.get('DUAL', None)
        if dual_cfg is None:
            # Backward-compatible bridge for existing HMDSNetLateFusion-style configs.
            dual_cfg = model_cfg.get('LLF', None)
        assert dual_cfg is not None, 'MODEL.DUAL config block is required for DualDetector'
        self.dual_cfg = dual_cfg
        self.use_historic_in_train = bool(dual_cfg.get('USE_HISTORIC_IN_TRAIN', True))
        self.use_historic_in_eval = bool(dual_cfg.get('USE_HISTORIC_IN_EVAL', self.use_historic_in_train))

        teacher_cfg = model_cfg.get('TEACHER', None)
        assert teacher_cfg is not None, 'MODEL.TEACHER config is required for DualDetector'
        build_once_branch(self, teacher_cfg, dual_cfg, dataset, prefix='DualDetector')
        self._build_dual_fusion(dual_cfg)
        self._load_historic_from_once(dual_cfg.get('TEACHER_CKPT', None))
        self._register_historic_grad_hooks()

        self._dense_head_idx = None
        for i, m in enumerate(self.module_list):
            if m is self.dense_head:
                self._dense_head_idx = i
                break
        assert self._dense_head_idx is not None, 'dense_head not found in module_list'

    @staticmethod
    def _as_plain_dict(cfg):
        if cfg is None:
            return {}
        if isinstance(cfg, str):
            return {'NAME': cfg}
        return cfg

    def _build_dual_fusion(self, dual_cfg):
        fusion_cfg = self._as_plain_dict(dual_cfg.get('FUSION', {'NAME': 'BEV_LATE'}))
        fusion_name = str(fusion_cfg.get('NAME', fusion_cfg.get('TYPE', 'BEV_LATE'))).upper()
        student_ch = self.backbone_2d.num_bev_features
        historic_ch = self.teacher_bev_channels
        gn_groups = int(fusion_cfg.get('GN_GROUPS', dual_cfg.get('LATE_FUSION_GN_GROUPS', 32)))
        relu_after = bool(fusion_cfg.get('RELU_AFTER_FUSE', dual_cfg.get('LATE_FUSION_RELU_AFTER_FUSE', True)))

        if fusion_name in ('BEV_LATE', 'LATE', 'BEV_LATE_CONCAT'):
            branch_gn = bool(fusion_cfg.get('BRANCH_GN', dual_cfg.get('LATE_FUSION_BRANCH_GN', True)))
            self.dual_fusion = BevLateConcatFusion(
                student_channels=student_ch,
                historic_channels=historic_ch,
                out_channels=student_ch,
                branch_gn=branch_gn,
                branch_gn_modern=fusion_cfg.get('BRANCH_GN_MODERN', dual_cfg.get('LATE_FUSION_BRANCH_GN_MODERN', None)),
                branch_gn_historic=fusion_cfg.get('BRANCH_GN_HISTORIC', dual_cfg.get('LATE_FUSION_BRANCH_GN_HISTORIC', None)),
                fused_gn=bool(fusion_cfg.get('FUSED_GN', dual_cfg.get('LATE_FUSION_FUSED_GN', True))),
                gn_groups_preferred=gn_groups,
                relu_after_fuse=relu_after,
                use_bn=bool(fusion_cfg.get('USE_BN', dual_cfg.get('LATE_FUSION_USE_BN', False))),
            )
        elif fusion_name in (
                'BEV_MULTI_SCALE', 'MULTI_SCALE', 'BEV_MULTISCALE',
                'BEV_MULTI_SCALE_SE', 'BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE',
                'BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE',
                'BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE'
            ):
            student_levels = list(self.backbone_2d.model_cfg.get('NUM_UPSAMPLE_FILTERS', []))
            historic_levels = list(self.teacher_backbone_2d.model_cfg.get('NUM_UPSAMPLE_FILTERS', []))
            if len(student_levels) == 0:
                student_levels = [student_ch]
            if len(historic_levels) == 0:
                historic_levels = [historic_ch]
            if fusion_name == 'BEV_MULTI_SCALE_SE':
                fusion_cls = BevMultiScaleSEFusion
            elif fusion_name in ('BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE'):
                fusion_cls = BevMultiScaleLevelGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE'):
                fusion_cls = BevMultiScaleSpatialGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE'):
                fusion_cls = BevMultiScaleResidualGateFusion
            else:
                fusion_cls = BevMultiScaleConcatFusion
            kwargs = {}
            if fusion_cls is BevMultiScaleSEFusion:
                kwargs.update({
                    'ca_reduction': int(fusion_cfg.get('CA_REDUCTION', 8)),
                    'ca_min_channels': int(fusion_cfg.get('CA_MIN_CHANNELS', 16)),
                })
            elif fusion_cls is BevMultiScaleLevelGateFusion:
                kwargs.update({
                    'level_gate_max_scale': float(fusion_cfg.get('LEVEL_GATE_MAX_SCALE', 2.0)),
                })
            elif fusion_cls is BevMultiScaleSpatialGateFusion:
                kwargs.update({
                    'spatial_gate_hidden_channels': int(fusion_cfg.get('SPATIAL_GATE_HIDDEN_CHANNELS', 64)),
                    'spatial_gate_kernel_size': int(fusion_cfg.get('SPATIAL_GATE_KERNEL_SIZE', 3)),
                    'spatial_gate_max_scale': float(fusion_cfg.get('SPATIAL_GATE_MAX_SCALE', 2.0)),
                })
            elif fusion_cls is BevMultiScaleResidualGateFusion:
                kwargs.update({
                    'residual_gate_hidden_channels': int(fusion_cfg.get('RESIDUAL_GATE_HIDDEN_CHANNELS', 64)),
                    'residual_gate_kernel_size': int(fusion_cfg.get('RESIDUAL_GATE_KERNEL_SIZE', 3)),
                    'residual_scale_init': float(fusion_cfg.get('RESIDUAL_SCALE_INIT', 0.1)),
                    'learnable_residual_scale': bool(fusion_cfg.get('LEARNABLE_RESIDUAL_SCALE', True)),
                    'gate_channels': int(fusion_cfg.get('RESIDUAL_GATE_CHANNELS', 1)),
                    'gate_init_bias': float(fusion_cfg.get('RESIDUAL_GATE_INIT_BIAS', 0.0)),
                })
            self.dual_fusion = fusion_cls(
                student_level_channels=student_levels,
                historic_level_channels=historic_levels,
                out_channels=student_ch,
                level_channels=int(fusion_cfg.get('LEVEL_CHANNELS', 64)),
                gn_groups_preferred=gn_groups,
                relu_after_fuse=relu_after,
                include_final_bev=bool(fusion_cfg.get('INCLUDE_FINAL_BEV', False)),
                student_final_channels=student_ch,
                historic_final_channels=historic_ch,
                **kwargs,
            )
        else:
            raise ValueError(f'Unsupported DUAL.FUSION.NAME: {fusion_name}')
        print(f'[DualDetector] Fusion={fusion_name}, student_ch={student_ch}, historic_ch={historic_ch}')

    def _register_historic_grad_hooks(self):
        scale = float(self.dual_cfg.get('HISTORIC_GRAD_SCALE', 0.1))
        if abs(scale - 1.0) < 1e-12:
            print('[DualDetector] HISTORIC_GRAD_SCALE=1.0')
            return

        def _make_hook(s):
            def _hook(grad):
                if grad is None:
                    return None
                return grad * s
            return _hook

        n_hooked = 0
        for name, p in self.named_parameters():
            if p.requires_grad and name.startswith('teacher_'):
                p.register_hook(_make_hook(scale))
                n_hooked += 1
        print(f'[DualDetector] Registered historic grad scale hook on {n_hooked} tensors (scale={scale}).')

    def _load_historic_from_once(self, ckpt_path):
        load_once_checkpoint_into_teacher_modules(self, ckpt_path, prefix='DualDetector')

    def _maybe_reload_historic_after_checkpoint(self, filename):
        if not self.dual_cfg.get('RELOAD_HISTORIC_FROM_ONCE', True):
            return
        if checkpoint_has_prefix_params(filename, 'teacher_'):
            print(
                '[DualDetector][HistoricLoad] detector checkpoint contains teacher_* params; '
                'skip ONCE reload to keep trained historic weights.'
            )
            return
        self._load_historic_from_once(self.dual_cfg.get('TEACHER_CKPT', None))

    def train(self, mode=True):
        super(DualDetector, self).train(mode)
        return self

    def forward(self, batch_dict):
        head_i = self._dense_head_idx
        for cur_module in self.module_list[:head_i]:
            batch_dict = cur_module(batch_dict)

        use_hist = (
            (self.use_historic_in_train if self.training else self.use_historic_in_eval)
            and ('teacher_voxels' in batch_dict)
        )
        if use_hist:
            hist_dict = forward_once_bev(self, batch_dict)
            batch_dict['spatial_features_2d'] = self.dual_fusion(
                batch_dict['spatial_features_2d'],
                hist_dict['spatial_features_2d'],
                student_levels=batch_dict.get('spatial_features_2d_levels', None),
                historic_levels=hist_dict.get('spatial_features_2d_levels', None),
            )
        else:
            batch_dict['spatial_features_2d'] = self.dual_fusion(
                batch_dict['spatial_features_2d'], None,
                student_levels=batch_dict.get('spatial_features_2d_levels', None),
            )

        for cur_module in self.module_list[head_i:]:
            batch_dict = cur_module(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            return {'loss': loss}, tb_dict, disp_dict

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
