"""Target-CNN detector with optional historic LiDAR CNN representation reuse."""

from __future__ import annotations

import torch

from .detector3d_template import Detector3DTemplate
from .. import dense_heads
from ..branches.configurable_bev_branch import build_bev_branch, forward_bev_branch, load_pretrained_branch
from ..dual.fusion import BevMultiScaleConcatFusion, BevMultiScaleResidualGateFusion
from ..dual.fusion.bev_multiscale_residual_gate_fusion import (
    ExplicitResidualCompatibilityGateFusion,
    ImplicitBevMultiScaleResidualGateFusion,
)


class PriorCnnFusionDetector(Detector3DTemplate):
    """A target CNN detector with an optional prior CNN representation branch.

    TARGET_BRANCH is always built. USE_PRIOR=false implements B0/B1.  Both
    branches should use INPUT_PREFIX=shared, which makes them consume the single
    shared_* voxelization created by the data processor.
    """

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        if model_cfg.get('TARGET_BRANCH', None) is None:
            raise ValueError('MODEL.TARGET_BRANCH is required')
        self.target_branch = build_bev_branch(self, 'target', model_cfg.TARGET_BRANCH, dataset)
        self.use_prior = bool(model_cfg.get('USE_PRIOR', model_cfg.get('PRIOR_BRANCH', None) is not None))
        if self.use_prior and model_cfg.get('PRIOR_BRANCH', None) is None:
            raise ValueError('MODEL.PRIOR_BRANCH is required when MODEL.USE_PRIOR is true')
        self.prior_branch = build_bev_branch(self, 'prior', model_cfg.PRIOR_BRANCH, dataset) if self.use_prior else None
        self.prior_frozen = bool(self.use_prior and model_cfg.PRIOR_BRANCH.get('FREEZE', False))

        load_pretrained_branch(self, self.target_branch, model_cfg.TARGET_BRANCH.get('PRETRAINED_CKPT', None),
                               log_prefix='PriorCnnFusionDetector][TargetLoad')
        if self.use_prior:
            load_pretrained_branch(self, self.prior_branch, model_cfg.PRIOR_BRANCH.get('PRETRAINED_CKPT', None),
                                   log_prefix='PriorCnnFusionDetector][PriorLoad')
            if self.prior_frozen:
                self._freeze_prior_branch()
        self.bev_fusion = self._build_fusion(model_cfg.get('FUSION', {'NAME': 'BEV_MULTI_SCALE'}))
        self.dense_head = self._build_dense_head()
        fusion_cfg = model_cfg.get('FUSION', {})
        self.inference_prior_mode = str(fusion_cfg.get('INFERENCE_PRIOR_MODE', 'NORMAL')).upper()
        if self.inference_prior_mode not in {'NORMAL', 'SHUFFLE_PRIOR', 'BYPASS_PRIOR'}:
            raise ValueError('FUSION.INFERENCE_PRIOR_MODE must be NORMAL, SHUFFLE_PRIOR, or BYPASS_PRIOR')
        self.latest_feature_shapes = {}

    def _freeze_prior_branch(self):
        for module in self.prior_branch['modules'].values():
            module.eval()
            for param in module.parameters():
                param.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        if self.prior_frozen:
            for module in self.prior_branch['modules'].values():
                module.eval()
        return self

    def _build_fusion(self, cfg):
        cfg = {} if cfg is None else ({'NAME': cfg} if isinstance(cfg, str) else cfg)
        name = str(cfg.get('NAME', cfg.get('TYPE', 'BEV_MULTI_SCALE'))).upper()
        target_ch = int(self.target_branch['bev_channels'])
        if not self.use_prior:
            return None
        prior_ch = int(self.prior_branch['bev_channels'])
        common = dict(
            student_level_channels=self.target_branch['level_channels'] or [target_ch],
            historic_level_channels=self.prior_branch['level_channels'] or [prior_ch],
            out_channels=int(cfg.get('OUT_CHANNELS', target_ch)),
            level_channels=int(cfg.get('LEVEL_CHANNELS', 64)),
            gn_groups_preferred=int(cfg.get('GN_GROUPS', 32)),
            relu_after_fuse=bool(cfg.get('RELU_AFTER_FUSE', True)),
            include_final_bev=bool(cfg.get('INCLUDE_FINAL_BEV', False)),
            student_final_channels=target_ch, historic_final_channels=prior_ch,
        )
        if name in ('BEV_MULTI_SCALE', 'MULTI_SCALE', 'BEV_MULTISCALE'):
            return BevMultiScaleConcatFusion(**common)
        if name in ('BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE'):
            residual_common = dict(
                **common,
                residual_gate_hidden_channels=int(cfg.get('RESIDUAL_GATE_HIDDEN_CHANNELS', 64)),
                residual_gate_kernel_size=int(cfg.get('RESIDUAL_GATE_KERNEL_SIZE', 3)),
                residual_scale_init=float(cfg.get('RESIDUAL_SCALE', cfg.get('RESIDUAL_SCALE_INIT', 0.05))),
                learnable_residual_scale=bool(cfg.get('LEARNABLE_RESIDUAL_SCALE', False)),
                gate_channels=int(cfg.get('RESIDUAL_GATE_CHANNELS', 1)),
                gate_init_bias=float(cfg.get('RESIDUAL_GATE_INIT_BIAS', 0.0)),
                fixed_gate=bool(cfg.get('FIXED_GATE', False)),
            )
            gate_type = str(cfg.get('GATE_TYPE', 'LEGACY')).upper()
            if gate_type == 'IMPLICIT_LOCAL_GLOBAL':
                if bool(cfg.get('FIXED_GATE', False)):
                    raise ValueError('E3 GATE_TYPE=IMPLICIT_LOCAL_GLOBAL requires FIXED_GATE=False')
                return ImplicitBevMultiScaleResidualGateFusion(
                    **residual_common,
                    feature_reduced_channels=int(cfg.get('FEATURE_REDUCED_CHANNELS', 16)),
                    inference_gate_mode=cfg.get('INFERENCE_GATE_MODE', 'SPATIAL'),
                    debug_stats_interval=int(cfg.get('DEBUG_STATS_INTERVAL', 0)),
                )
            if gate_type == 'EXPLICIT_RESIDUAL_COMPATIBILITY':
                if bool(cfg.get('FIXED_GATE', False)):
                    raise ValueError(
                        'E4 GATE_TYPE=EXPLICIT_RESIDUAL_COMPATIBILITY requires FIXED_GATE=False'
                    )
                return ExplicitResidualCompatibilityGateFusion(
                    **residual_common,
                    feature_reduced_channels=int(cfg.get('FEATURE_REDUCED_CHANNELS', 16)),
                    inference_gate_mode=cfg.get('INFERENCE_GATE_MODE', 'SPATIAL'),
                    debug_stats_interval=int(cfg.get('DEBUG_STATS_INTERVAL', 0)),
                    inference_q_mode=cfg.get('INFERENCE_Q_MODE', 'NORMAL'),
                    q_ratio_clip=float(cfg.get('Q_RATIO_CLIP', 3.0)),
                    q_l1_clip=float(cfg.get('Q_L1_CLIP', 3.0)),
                    q_eps=float(cfg.get('Q_EPS', 1e-6)),
                    q_detach=bool(cfg.get('Q_DETACH', True)),
                    q_shuffle_seed=int(cfg.get('Q_SHUFFLE_SEED', 666)),
                )
            if gate_type not in ('LEGACY', ''):
                raise ValueError(f'Unsupported FUSION.GATE_TYPE: {gate_type}')
            return BevMultiScaleResidualGateFusion(**residual_common)
        raise ValueError(f'Unsupported MODEL.FUSION.NAME: {name}')

    def _build_dense_head(self):
        input_channels = int(self.model_cfg.get('FUSION', {}).get(
            'OUT_CHANNELS', self.target_branch['bev_channels']
        )) if self.use_prior else int(self.target_branch['bev_channels'])
        dense_head = dense_heads.__all__[self.model_cfg.DENSE_HEAD.NAME](
            model_cfg=self.model_cfg.DENSE_HEAD, input_channels=input_channels,
            num_class=self.num_class if not self.model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
            class_names=self.class_names, grid_size=self.target_branch['grid_size'],
            point_cloud_range=self.target_branch['point_cloud_range'],
            predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False),
            voxel_size=self.target_branch['voxel_size'],
        )
        self.add_module('dense_head', dense_head)
        return dense_head

    def _forward_prior(self, batch_dict):
        if self.prior_frozen:
            with torch.no_grad():
                return forward_bev_branch(self.prior_branch, batch_dict)
        return forward_bev_branch(self.prior_branch, batch_dict)

    def _active_prior_mode(self):
        # Diagnostics are evaluation-only; training always retains correctly
        # paired prior/target features.
        return 'NORMAL' if self.training else self.inference_prior_mode

    @staticmethod
    def _shuffle_prior_features(prior_dict):
        prior_bev = prior_dict['spatial_features_2d']
        batch_size = int(prior_bev.shape[0])
        if batch_size < 2:
            raise RuntimeError(
                'SHUFFLE_PRIOR requires batch_size >= 2. Use BYPASS_PRIOR for single-sample evaluation.'
            )
        # The same cyclic permutation preserves each prior sample's scale
        # pyramid while breaking target/prior sample correspondence.
        perm = torch.roll(torch.arange(batch_size, device=prior_bev.device), shifts=1)
        shuffled = dict(prior_dict)
        shuffled['spatial_features_2d'] = prior_bev.index_select(0, perm)
        levels = prior_dict.get('spatial_features_2d_levels')
        if levels is not None:
            shuffled['spatial_features_2d_levels'] = [feat.index_select(0, perm) for feat in levels]
        return shuffled

    def forward(self, batch_dict):
        target_dict = forward_bev_branch(self.target_branch, batch_dict)
        target_bev = target_dict['spatial_features_2d']
        prior_mode = self._active_prior_mode()
        prior_dict = None
        if self.use_prior and prior_mode != 'BYPASS_PRIOR':
            prior_dict = self._forward_prior(batch_dict)
            if prior_mode == 'SHUFFLE_PRIOR':
                prior_dict = self._shuffle_prior_features(prior_dict)

        fused_bev = target_bev if self.bev_fusion is None else self.bev_fusion(
            target_bev,
            None if prior_dict is None else prior_dict['spatial_features_2d'],
            student_levels=target_dict.get('spatial_features_2d_levels'),
            historic_levels=None if prior_dict is None else prior_dict.get('spatial_features_2d_levels'),
        )
        batch_dict['spatial_features_2d'] = fused_bev
        self.latest_feature_shapes = {
            'target_bev': tuple(target_bev.shape),
            'prior_bev': tuple(prior_dict['spatial_features_2d'].shape) if prior_dict is not None else None,
            'fused_bev': tuple(fused_bev.shape),
            'prior_mode': prior_mode.lower(),
        }
        if self.bev_fusion is not None and hasattr(self.bev_fusion, 'get_debug_stats'):
            self.latest_feature_shapes['fusion_debug'] = self.bev_fusion.get_debug_stats()

        batch_dict = self.dense_head(batch_dict)
        self.latest_feature_shapes['dense_head_input'] = tuple(fused_bev.shape)
        self.latest_feature_shapes['dense_head'] = [
            {key: tuple(value.shape) for key, value in pred.items() if torch.is_tensor(value)}
            for pred in self.dense_head.forward_ret_dict.get('pred_dicts', [])
        ]
        if self.training:
            loss, tb_dict = self.dense_head.get_loss()
            fusion_stats = self.bev_fusion.get_debug_stats() if (
                self.bev_fusion is not None and hasattr(self.bev_fusion, 'get_debug_stats')
            ) else {}
            numeric_stats = {
                f'fusion/{key}': value for key, value in fusion_stats.items()
                if isinstance(value, (int, float))
            }
            return {'loss': loss}, {'loss_rpn': loss.item(), **tb_dict, **numeric_stats}, {}
        return self.post_processing(batch_dict)

    def post_processing(self, batch_dict):
        if 'final_box_dicts' not in batch_dict:
            return super().post_processing(batch_dict)
        final_pred_dict, recall_dict = batch_dict['final_box_dicts'], {}
        for index in range(batch_dict['batch_size']):
            recall_dict = self.generate_recall_record(
                box_preds=final_pred_dict[index]['pred_boxes'], recall_dict=recall_dict,
                batch_index=index, data_dict=batch_dict,
                thresh_list=self.model_cfg.POST_PROCESSING.RECALL_THRESH_LIST,
            )
        return final_pred_dict, recall_dict
