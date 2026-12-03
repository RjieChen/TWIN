"""Two-branch CNN/Transformer BEV fusion detector."""

from __future__ import annotations

import torch

from .detector3d_template import Detector3DTemplate
from .. import dense_heads
from ..branches.configurable_bev_branch import (
    build_bev_branch,
    forward_bev_branch,
    load_pretrained_branch,
)
from ..dual.fusion import (
    BevLateConcatFusion,
    BevMultiScaleConcatFusion,
    BevMultiScaleLevelGateFusion,
    BevMultiScaleSpatialGateFusion,
    BevMultiScaleExplicitCnnGateFusion,
    BevMultiScaleImplicitCnnGateFusion,
    BevMultiScaleCnnLevelSpatialGateFusion,
    BevMultiScaleSEFusion,
    BevMultiScaleResidualGateFusion,
    BevAlignedResidualGateFusion,
    BevClassSpecificFusion,
)


class CnnTransFusionDetector(Detector3DTemplate):
    """Config-driven CNN + Transformer detector with symmetric branch definitions."""

    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.debug_cfg = self._as_plain_dict(model_cfg.get('DEBUG', {}))
        self.debug_finite_check = bool(self.debug_cfg.get('FINITE_CHECK', False))
        self.debug_stats_interval = int(self.debug_cfg.get('STATS_INTERVAL', 0))
        self.debug_print_nonfinite = bool(self.debug_cfg.get('PRINT_NONFINITE', True))
        self._debug_forward_count = 0
        self._latest_debug_stats = {}
        self._reported_nonfinite = set()

        assert model_cfg.get('CNN_BRANCH', None) is not None, 'MODEL.CNN_BRANCH is required'
        assert model_cfg.get('TRANS_BRANCH', None) is not None, 'MODEL.TRANS_BRANCH is required'

        self.cnn_branch = build_bev_branch(self, 'cnn', model_cfg.CNN_BRANCH, dataset)
        self.trans_branch = build_bev_branch(self, 'trans', model_cfg.TRANS_BRANCH, dataset)
        self.bev_fusion = self._build_fusion(model_cfg.get('FUSION', {'NAME': 'BEV_MULTI_SCALE'}))

        fusion_cfg = self._as_plain_dict(model_cfg.get('FUSION', {}))
        fusion_name = str(fusion_cfg.get('NAME', '')).upper()
        if fusion_name == 'BEV_CLASS_SPECIFIC':
            out_ch = int(fusion_cfg.get('OUT_CHANNELS', self.trans_branch['bev_channels']))
            num_cls = int(fusion_cfg.get('NUM_CLASSES', self.num_class))
            self.model_cfg.DENSE_HEAD['INPUT_CHANNELS_OVERRIDE'] = out_ch * num_cls

        self.dense_head = self._build_dense_head()
        self._latest_gt_boxes = None

        load_pretrained_branch(
            self, self.cnn_branch, model_cfg.CNN_BRANCH.get('PRETRAINED_CKPT', None),
            log_prefix='CnnTransFusionDetector][CNNLoad',
        )
        load_pretrained_branch(
            self, self.trans_branch, model_cfg.TRANS_BRANCH.get('PRETRAINED_CKPT', None),
            log_prefix='CnnTransFusionDetector][TransLoad',
        )
        self._register_branch_grad_hooks()

    @staticmethod
    def _as_plain_dict(cfg):
        if cfg is None:
            return {}
        if isinstance(cfg, str):
            return {'NAME': cfg}
        return cfg

    def _build_fusion(self, fusion_cfg):
        fusion_cfg = self._as_plain_dict(fusion_cfg)
        fusion_name = str(fusion_cfg.get('NAME', fusion_cfg.get('TYPE', 'BEV_MULTI_SCALE'))).upper()
        cnn_ch = int(self.cnn_branch['bev_channels'])
        trans_ch = int(self.trans_branch['bev_channels'])
        out_ch = int(fusion_cfg.get('OUT_CHANNELS', trans_ch))
        gn_groups = int(fusion_cfg.get('GN_GROUPS', 32))
        relu_after = bool(fusion_cfg.get('RELU_AFTER_FUSE', True))
        if fusion_name in ('BEV_ALIGNED_RESIDUAL_GATE', 'ALIGNED_RESIDUAL_GATE', 'FINAL_RESIDUAL_GATE'):
            return BevAlignedResidualGateFusion(
                student_channels=trans_ch,
                historic_channels=cnn_ch,
                out_channels=out_ch,
                align_mid_channels=fusion_cfg.get('ALIGN_MID_CHANNELS', None),
                delta_hidden_channels=fusion_cfg.get('DELTA_HIDDEN_CHANNELS', None),
                gate_hidden_channels=int(fusion_cfg.get('GATE_HIDDEN_CHANNELS', 64)),
                gate_channels=int(fusion_cfg.get('GATE_CHANNELS', 1)),
                residual_scale_init=float(fusion_cfg.get('RESIDUAL_SCALE_INIT', 0.05)),
                learnable_residual_scale=bool(fusion_cfg.get('LEARNABLE_RESIDUAL_SCALE', True)),
                max_inject_ratio=fusion_cfg.get('MAX_INJECT_RATIO', None),
                gate_init_bias=float(fusion_cfg.get('GATE_INIT_BIAS', -2.0)),
                zero_init_delta=bool(fusion_cfg.get('ZERO_INIT_DELTA', True)),
                align_final_init=fusion_cfg.get('ALIGN_FINAL_INIT', 'small'),
                gn_groups_preferred=gn_groups,
                activation=fusion_cfg.get('ACTIVATION', 'relu'),
            )

        if fusion_name in ('BEV_LATE', 'LATE', 'BEV_LATE_CONCAT'):
            return BevLateConcatFusion(
                student_channels=trans_ch,
                historic_channels=cnn_ch,
                out_channels=out_ch,
                branch_gn=bool(fusion_cfg.get('BRANCH_GN', True)),
                branch_gn_modern=fusion_cfg.get('BRANCH_GN_TRANS', None),
                branch_gn_historic=fusion_cfg.get('BRANCH_GN_CNN', None),
                fused_gn=bool(fusion_cfg.get('FUSED_GN', True)),
                gn_groups_preferred=gn_groups,
                relu_after_fuse=relu_after,
                use_bn=bool(fusion_cfg.get('USE_BN', False)),
            )

        if fusion_name in (
            'BEV_MULTI_SCALE', 'MULTI_SCALE', 'BEV_MULTISCALE',
            'BEV_MULTI_SCALE_SE', 'BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE',
            'BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE',
            'BEV_MULTI_SCALE_EXPLICIT_CNN_GATE', 'EXPLICIT_CNN_GATE',
            'BEV_MULTI_SCALE_IMPLICIT_CNN_GATE', 'IMPLICIT_CNN_GATE',
            'BEV_MULTI_SCALE_CNN_LEVEL_SPATIAL_GATE', 'CNN_LEVEL_SPATIAL_GATE',
            'BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE',
        ):
            if fusion_name == 'BEV_MULTI_SCALE_SE':
                fusion_cls = BevMultiScaleSEFusion
            elif fusion_name in ('BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE'):
                fusion_cls = BevMultiScaleLevelGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE'):
                fusion_cls = BevMultiScaleSpatialGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_EXPLICIT_CNN_GATE', 'EXPLICIT_CNN_GATE'):
                fusion_cls = BevMultiScaleExplicitCnnGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_IMPLICIT_CNN_GATE', 'IMPLICIT_CNN_GATE'):
                fusion_cls = BevMultiScaleImplicitCnnGateFusion
            elif fusion_name in ('BEV_MULTI_SCALE_CNN_LEVEL_SPATIAL_GATE', 'CNN_LEVEL_SPATIAL_GATE'):
                fusion_cls = BevMultiScaleCnnLevelSpatialGateFusion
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
            elif fusion_cls in (
                BevMultiScaleExplicitCnnGateFusion,
                BevMultiScaleImplicitCnnGateFusion,
                BevMultiScaleCnnLevelSpatialGateFusion,
            ):
                kwargs.update({
                    'feature_reduced_channels': int(fusion_cfg.get('FEATURE_REDUCED_CHANNELS', 16)),
                    'gate_hidden_channels': int(fusion_cfg.get('GATE_HIDDEN_CHANNELS', 32)),
                    'gate_kernel_size': int(fusion_cfg.get('GATE_KERNEL_SIZE', 3)),
                    'gate_max_scale': float(fusion_cfg.get('GATE_MAX_SCALE', 2.0)),
                    'gate_init_value': float(fusion_cfg.get('GATE_INIT_VALUE', 1.0)),
                    'gate_init_seed': int(fusion_cfg.get('GATE_INIT_SEED', 1666)),
                    'inference_gate_mode': fusion_cfg.get('INFERENCE_GATE_MODE', 'SPATIAL'),
                    'debug_stats_interval': int(fusion_cfg.get('DEBUG_STATS_INTERVAL', 0)),
                })
                if fusion_cls is BevMultiScaleExplicitCnnGateFusion:
                    kwargs.update({
                        'inference_q_mode': fusion_cfg.get('INFERENCE_Q_MODE', 'NORMAL'),
                        'q_ratio_clip': float(fusion_cfg.get('Q_RATIO_CLIP', 3.0)),
                        'q_l1_clip': float(fusion_cfg.get('Q_L1_CLIP', 3.0)),
                        'q_eps': float(fusion_cfg.get('Q_EPS', 1e-6)),
                        'q_detach': bool(fusion_cfg.get('Q_DETACH', True)),
                        'q_shuffle_seed': int(fusion_cfg.get('Q_SHUFFLE_SEED', 666)),
                    })
                if fusion_cls is BevMultiScaleCnnLevelSpatialGateFusion:
                    kwargs['cnn_level_gate_max_scale'] = float(
                        fusion_cfg.get('CNN_LEVEL_GATE_MAX_SCALE', 2.0)
                    )
            elif fusion_cls is BevMultiScaleResidualGateFusion:
                kwargs.update({
                    'residual_gate_hidden_channels': int(fusion_cfg.get('RESIDUAL_GATE_HIDDEN_CHANNELS', 64)),
                    'residual_gate_kernel_size': int(fusion_cfg.get('RESIDUAL_GATE_KERNEL_SIZE', 3)),
                    'residual_scale_init': float(fusion_cfg.get('RESIDUAL_SCALE', fusion_cfg.get('RESIDUAL_SCALE_INIT', 0.1))),
                    'fixed_gate': bool(fusion_cfg.get('FIXED_GATE', False)),
                    'learnable_residual_scale': bool(fusion_cfg.get('LEARNABLE_RESIDUAL_SCALE', True)),
                    'gate_channels': int(fusion_cfg.get('RESIDUAL_GATE_CHANNELS', 1)),
                    'gate_init_bias': float(fusion_cfg.get('RESIDUAL_GATE_INIT_BIAS', 0.0)),
                })
            return fusion_cls(
                student_level_channels=self.trans_branch['level_channels'] or [trans_ch],
                historic_level_channels=self.cnn_branch['level_channels'] or [cnn_ch],
                out_channels=out_ch,
                level_channels=int(fusion_cfg.get('LEVEL_CHANNELS', 64)),
                gn_groups_preferred=gn_groups,
                relu_after_fuse=relu_after,
                include_final_bev=bool(fusion_cfg.get('INCLUDE_FINAL_BEV', False)),
                student_final_channels=trans_ch,
                historic_final_channels=cnn_ch,
                **kwargs,
            )

        if fusion_name in ('BEV_CLASS_SPECIFIC', 'CLASS_SPECIFIC_FUSION'):
            return BevClassSpecificFusion(
                student_level_channels=self.trans_branch['level_channels'] or [trans_ch],
                historic_level_channels=self.cnn_branch['level_channels'] or [cnn_ch],
                out_channels=out_ch,
                num_classes=int(fusion_cfg.get('NUM_CLASSES', 3)),
                level_channels=int(fusion_cfg.get('LEVEL_CHANNELS', 64)),
                gn_groups_preferred=gn_groups,
                relu_after_fuse=relu_after,
                gate_init_bias=float(fusion_cfg.get('GATE_INIT_BIAS', 0.0)),
                gate_hidden_channels=int(fusion_cfg.get('GATE_HIDDEN_CHANNELS', 64)),
                include_final_bev=bool(fusion_cfg.get('INCLUDE_FINAL_BEV', False)),
                student_final_channels=trans_ch,
                historic_final_channels=cnn_ch,
                gather_stats=bool(fusion_cfg.get('GATHER_STATS', True)),
            )

        raise ValueError(f'Unsupported MODEL.FUSION.NAME: {fusion_name}')

    def _build_dense_head(self):
        override = self.model_cfg.DENSE_HEAD.get('INPUT_CHANNELS_OVERRIDE', None)
        if override is not None:
            input_channels = int(override)
        else:
            input_channels = int(self.model_cfg.get('FUSION', {}).get(
                'OUT_CHANNELS', self.trans_branch['bev_channels']
            ))
        dense_head = dense_heads.__all__[self.model_cfg.DENSE_HEAD.NAME](
            model_cfg=self.model_cfg.DENSE_HEAD,
            input_channels=input_channels,
            num_class=self.num_class if not self.model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
            class_names=self.class_names,
            grid_size=self.trans_branch['grid_size'],
            point_cloud_range=self.trans_branch['point_cloud_range'],
            predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False),
            voxel_size=self.trans_branch['voxel_size'],
        )
        self.add_module('dense_head', dense_head)
        return dense_head

    def _register_branch_grad_hooks(self):
        scale_cfg = self.model_cfg.get('BRANCH_GRAD_SCALE', {})
        for branch_name in ('cnn', 'trans'):
            scale = float(scale_cfg.get(branch_name.upper(), scale_cfg.get(branch_name, 1.0)))
            if abs(scale - 1.0) < 1e-12:
                continue

            def _make_hook(s):
                def _hook(grad):
                    if grad is None:
                        return None
                    return grad * s
                return _hook

            n_hooked = 0
            for name, param in self.named_parameters():
                if param.requires_grad and name.startswith(f'{branch_name}_'):
                    param.register_hook(_make_hook(scale))
                    n_hooked += 1
            print(f'[CnnTransFusionDetector] {branch_name} grad scale={scale}, hooked={n_hooked}')

    @staticmethod
    def _debug_tensor_stats(name, tensor):
        if tensor is None or not torch.is_tensor(tensor):
            return {}
        with torch.no_grad():
            data = tensor.detach()
            finite = torch.isfinite(data)
            total = int(data.numel())
            finite_count = int(finite.sum().item()) if total > 0 else 0
            stats = {
                f'{name}_finite': float(finite_count / max(total, 1)),
                f'{name}_numel': float(total),
            }
            if finite_count == 0:
                stats.update({
                    f'{name}_mean': float('nan'),
                    f'{name}_std': float('nan'),
                    f'{name}_min': float('nan'),
                    f'{name}_max': float('nan'),
                    f'{name}_absmax': float('nan'),
                })
                return stats
            vals = data[finite].float()
            stats.update({
                f'{name}_mean': float(vals.mean().item()),
                f'{name}_std': float(vals.std(unbiased=False).item()) if vals.numel() > 1 else 0.0,
                f'{name}_min': float(vals.min().item()),
                f'{name}_max': float(vals.max().item()),
                f'{name}_absmax': float(vals.abs().max().item()),
            })
            return stats

    def _debug_collect_tensor(self, name, tensor, stats):
        cur = self._debug_tensor_stats(name, tensor)
        stats.update(cur)
        if (
            self.debug_print_nonfinite
            and cur.get(f'{name}_finite', 1.0) < 1.0
            and name not in self._reported_nonfinite
        ):
            self._reported_nonfinite.add(name)
            print(
                f'[CnnTransFusionDetector][NONFINITE] {name}: '
                f'finite={cur.get(f"{name}_finite", 0.0):.6f}, '
                f'shape={tuple(tensor.shape) if torch.is_tensor(tensor) else None}, '
                f'min={cur.get(f"{name}_min")}, max={cur.get(f"{name}_max")}, '
                f'absmax={cur.get(f"{name}_absmax")} '
                f'forward_count={self._debug_forward_count}'
            )

    def _debug_collect_pred_dicts(self, pred_dicts, stats):
        if not pred_dicts:
            return
        for head_idx, pred_dict in enumerate(pred_dicts):
            for key, value in pred_dict.items():
                self._debug_collect_tensor(f'debug_pred_h{head_idx}_{key}', value, stats)

    def _should_collect_debug_stats(self):
        if not self.debug_finite_check:
            return False
        if self.debug_stats_interval <= 0:
            return True
        return self._debug_forward_count % self.debug_stats_interval == 0

    def forward(self, batch_dict):
        self._debug_forward_count += 1
        collect_debug = self._should_collect_debug_stats()
        debug_stats = {}

        cnn_dict = forward_bev_branch(self.cnn_branch, batch_dict)
        trans_dict = forward_bev_branch(self.trans_branch, batch_dict)

        if collect_debug:
            self._debug_collect_tensor('debug_cnn_bev', cnn_dict.get('spatial_features_2d'), debug_stats)
            self._debug_collect_tensor('debug_trans_bev', trans_dict.get('spatial_features_2d'), debug_stats)
            for idx, feat in enumerate(cnn_dict.get('spatial_features_2d_levels', []) or []):
                self._debug_collect_tensor(f'debug_cnn_level{idx}', feat, debug_stats)
            for idx, feat in enumerate(trans_dict.get('spatial_features_2d_levels', []) or []):
                self._debug_collect_tensor(f'debug_trans_level{idx}', feat, debug_stats)

        batch_dict['spatial_features_2d'] = self.bev_fusion(
            trans_dict['spatial_features_2d'],
            cnn_dict['spatial_features_2d'],
            student_levels=trans_dict.get('spatial_features_2d_levels', None),
            historic_levels=cnn_dict.get('spatial_features_2d_levels', None),
        )
        if collect_debug:
            self._debug_collect_tensor('debug_fused_bev', batch_dict.get('spatial_features_2d'), debug_stats)

        batch_dict = self.dense_head(batch_dict)
        if collect_debug:
            self._debug_collect_pred_dicts(self.dense_head.forward_ret_dict.get('pred_dicts', []), debug_stats)
        self._latest_debug_stats = debug_stats
        self._latest_gt_boxes = batch_dict.get('gt_boxes', None)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            return {'loss': loss}, tb_dict, disp_dict

        pred_dicts, recall_dicts = self.post_processing(batch_dict)
        return pred_dicts, recall_dicts

    def post_processing(self, batch_dict):
        if 'final_box_dicts' not in batch_dict:
            return super().post_processing(batch_dict)

        post_process_cfg = self.model_cfg.POST_PROCESSING
        final_pred_dict = batch_dict['final_box_dicts']
        recall_dict = {}
        for index in range(batch_dict['batch_size']):
            recall_dict = self.generate_recall_record(
                box_preds=final_pred_dict[index]['pred_boxes'],
                recall_dict=recall_dict,
                batch_index=index,
                data_dict=batch_dict,
                thresh_list=post_process_cfg.RECALL_THRESH_LIST,
            )

        return final_pred_dict, recall_dict

    def get_training_loss(self):
        disp_dict = {}
        loss_rpn, tb_dict = self.dense_head.get_loss()
        tb_dict = {'loss_rpn': loss_rpn.item(), **tb_dict}
        if isinstance(self.bev_fusion, BevClassSpecificFusion):
            tb_dict.update(self.bev_fusion.get_gate_bias_stats())
            tb_dict.update(self.bev_fusion.get_alpha_global_stats())
            if self._latest_gt_boxes is not None:
                tb_dict.update(self.bev_fusion.sample_alpha_at_gt_centers(
                    batch_dict={'gt_boxes': self._latest_gt_boxes},
                    point_cloud_range=self.trans_branch['point_cloud_range'],
                ))
        if hasattr(self.bev_fusion, 'get_debug_stats'):
            for key, value in self.bev_fusion.get_debug_stats().items():
                tb_dict[key] = value.item() if hasattr(value, 'item') else value
        if self.debug_finite_check:
            tb_dict.update(self._latest_debug_stats)
        return loss_rpn, tb_dict, disp_dict


# """Two-branch CNN/Transformer BEV fusion detector."""

# from __future__ import annotations

# from .detector3d_template import Detector3DTemplate
# from .. import dense_heads
# from ..branches.configurable_bev_branch import (
#     build_bev_branch,
#     forward_bev_branch,
#     load_pretrained_branch,
# )
# from ..dual.fusion import (
#     BevLateConcatFusion,
#     BevMultiScaleConcatFusion,
#     BevMultiScaleLevelGateFusion,
#     BevMultiScaleSpatialGateFusion,
#     BevMultiScaleSEFusion,
#     BevMultiScaleResidualGateFusion,
#     BevAlignedResidualGateFusion,
# )


# class CnnTransFusionDetector(Detector3DTemplate):
#     """Config-driven CNN + Transformer detector with symmetric branch definitions."""

#     def __init__(self, model_cfg, num_class, dataset):
#         super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)

#         assert model_cfg.get('CNN_BRANCH', None) is not None, 'MODEL.CNN_BRANCH is required'
#         assert model_cfg.get('TRANS_BRANCH', None) is not None, 'MODEL.TRANS_BRANCH is required'

#         self.cnn_branch = build_bev_branch(self, 'cnn', model_cfg.CNN_BRANCH, dataset)
#         self.trans_branch = build_bev_branch(self, 'trans', model_cfg.TRANS_BRANCH, dataset)
#         self.bev_fusion = self._build_fusion(model_cfg.get('FUSION', {'NAME': 'BEV_MULTI_SCALE'}))
#         self.dense_head = self._build_dense_head()

#         load_pretrained_branch(
#             self, self.cnn_branch, model_cfg.CNN_BRANCH.get('PRETRAINED_CKPT', None),
#             log_prefix='CnnTransFusionDetector][CNNLoad',
#         )
#         load_pretrained_branch(
#             self, self.trans_branch, model_cfg.TRANS_BRANCH.get('PRETRAINED_CKPT', None),
#             log_prefix='CnnTransFusionDetector][TransLoad',
#         )
#         self._register_branch_grad_hooks()

#     @staticmethod
#     def _as_plain_dict(cfg):
#         if cfg is None:
#             return {}
#         if isinstance(cfg, str):
#             return {'NAME': cfg}
#         return cfg

#     def _build_fusion(self, fusion_cfg):
#         fusion_cfg = self._as_plain_dict(fusion_cfg)
#         fusion_name = str(fusion_cfg.get('NAME', fusion_cfg.get('TYPE', 'BEV_MULTI_SCALE'))).upper()
#         cnn_ch = int(self.cnn_branch['bev_channels'])
#         trans_ch = int(self.trans_branch['bev_channels'])
#         out_ch = int(fusion_cfg.get('OUT_CHANNELS', trans_ch))
#         gn_groups = int(fusion_cfg.get('GN_GROUPS', 32))
#         relu_after = bool(fusion_cfg.get('RELU_AFTER_FUSE', True))
#         if fusion_name in ('BEV_ALIGNED_RESIDUAL_GATE', 'ALIGNED_RESIDUAL_GATE', 'FINAL_RESIDUAL_GATE'):
#             return BevAlignedResidualGateFusion(
#                 student_channels=trans_ch,
#                 historic_channels=cnn_ch,
#                 out_channels=out_ch,
#                 align_mid_channels=fusion_cfg.get('ALIGN_MID_CHANNELS', None),
#                 delta_hidden_channels=fusion_cfg.get('DELTA_HIDDEN_CHANNELS', None),
#                 gate_hidden_channels=int(fusion_cfg.get('GATE_HIDDEN_CHANNELS', 64)),
#                 gate_channels=int(fusion_cfg.get('GATE_CHANNELS', 1)),
#                 residual_scale_init=float(fusion_cfg.get('RESIDUAL_SCALE_INIT', 0.05)),
#                 learnable_residual_scale=bool(fusion_cfg.get('LEARNABLE_RESIDUAL_SCALE', True)),
#                 gate_init_bias=float(fusion_cfg.get('GATE_INIT_BIAS', -2.0)),
#                 zero_init_delta=bool(fusion_cfg.get('ZERO_INIT_DELTA', True)),
#                 align_final_init=fusion_cfg.get('ALIGN_FINAL_INIT', 'small'),
#                 gn_groups_preferred=gn_groups,
#                 activation=fusion_cfg.get('ACTIVATION', 'relu'),
#             )

#         if fusion_name in ('BEV_LATE', 'LATE', 'BEV_LATE_CONCAT'):
#             return BevLateConcatFusion(
#                 student_channels=trans_ch,
#                 historic_channels=cnn_ch,
#                 out_channels=out_ch,
#                 branch_gn=bool(fusion_cfg.get('BRANCH_GN', True)),
#                 branch_gn_modern=fusion_cfg.get('BRANCH_GN_TRANS', None),
#                 branch_gn_historic=fusion_cfg.get('BRANCH_GN_CNN', None),
#                 fused_gn=bool(fusion_cfg.get('FUSED_GN', True)),
#                 gn_groups_preferred=gn_groups,
#                 relu_after_fuse=relu_after,
#                 use_bn=bool(fusion_cfg.get('USE_BN', False)),
#             )

#         if fusion_name in (
#             'BEV_MULTI_SCALE', 'MULTI_SCALE', 'BEV_MULTISCALE',
#             'BEV_MULTI_SCALE_SE', 'BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE',
#             'BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE',
#             'BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE',
#         ):
#             if fusion_name == 'BEV_MULTI_SCALE_SE':
#                 fusion_cls = BevMultiScaleSEFusion
#             elif fusion_name in ('BEV_MULTI_SCALE_LEVEL_GATE', 'LEVEL_GATE'):
#                 fusion_cls = BevMultiScaleLevelGateFusion
#             elif fusion_name in ('BEV_MULTI_SCALE_SPATIAL_GATE', 'SPATIAL_GATE'):
#                 fusion_cls = BevMultiScaleSpatialGateFusion
#             elif fusion_name in ('BEV_MULTI_SCALE_RESIDUAL_GATE', 'RESIDUAL_GATE'):
#                 fusion_cls = BevMultiScaleResidualGateFusion
#             else:
#                 fusion_cls = BevMultiScaleConcatFusion

#             kwargs = {}
#             if fusion_cls is BevMultiScaleSEFusion:
#                 kwargs.update({
#                     'ca_reduction': int(fusion_cfg.get('CA_REDUCTION', 8)),
#                     'ca_min_channels': int(fusion_cfg.get('CA_MIN_CHANNELS', 16)),
#                 })
#             elif fusion_cls is BevMultiScaleLevelGateFusion:
#                 kwargs.update({
#                     'level_gate_max_scale': float(fusion_cfg.get('LEVEL_GATE_MAX_SCALE', 2.0)),
#                 })
#             elif fusion_cls is BevMultiScaleSpatialGateFusion:
#                 kwargs.update({
#                     'spatial_gate_hidden_channels': int(fusion_cfg.get('SPATIAL_GATE_HIDDEN_CHANNELS', 64)),
#                     'spatial_gate_kernel_size': int(fusion_cfg.get('SPATIAL_GATE_KERNEL_SIZE', 3)),
#                     'spatial_gate_max_scale': float(fusion_cfg.get('SPATIAL_GATE_MAX_SCALE', 2.0)),
#                 })
#             elif fusion_cls is BevMultiScaleResidualGateFusion:
#                 kwargs.update({
#                     'residual_gate_hidden_channels': int(fusion_cfg.get('RESIDUAL_GATE_HIDDEN_CHANNELS', 64)),
#                     'residual_gate_kernel_size': int(fusion_cfg.get('RESIDUAL_GATE_KERNEL_SIZE', 3)),
#                     'residual_scale_init': float(fusion_cfg.get('RESIDUAL_SCALE_INIT', 0.1)),
#                     'learnable_residual_scale': bool(fusion_cfg.get('LEARNABLE_RESIDUAL_SCALE', True)),
#                     'gate_channels': int(fusion_cfg.get('RESIDUAL_GATE_CHANNELS', 1)),
#                     'gate_init_bias': float(fusion_cfg.get('RESIDUAL_GATE_INIT_BIAS', 0.0)),
#                 })
#             return fusion_cls(
#                 student_level_channels=self.trans_branch['level_channels'] or [trans_ch],
#                 historic_level_channels=self.cnn_branch['level_channels'] or [cnn_ch],
#                 out_channels=out_ch,
#                 level_channels=int(fusion_cfg.get('LEVEL_CHANNELS', 64)),
#                 gn_groups_preferred=gn_groups,
#                 relu_after_fuse=relu_after,
#                 include_final_bev=bool(fusion_cfg.get('INCLUDE_FINAL_BEV', False)),
#                 student_final_channels=trans_ch,
#                 historic_final_channels=cnn_ch,
#                 **kwargs,
#             )

#         raise ValueError(f'Unsupported MODEL.FUSION.NAME: {fusion_name}')

#     def _build_dense_head(self):
#         input_channels = int(self.model_cfg.get('FUSION', {}).get(
#             'OUT_CHANNELS', self.trans_branch['bev_channels']
#         ))
#         dense_head = dense_heads.__all__[self.model_cfg.DENSE_HEAD.NAME](
#             model_cfg=self.model_cfg.DENSE_HEAD,
#             input_channels=input_channels,
#             num_class=self.num_class if not self.model_cfg.DENSE_HEAD.CLASS_AGNOSTIC else 1,
#             class_names=self.class_names,
#             grid_size=self.trans_branch['grid_size'],
#             point_cloud_range=self.trans_branch['point_cloud_range'],
#             predict_boxes_when_training=self.model_cfg.get('ROI_HEAD', False),
#             voxel_size=self.trans_branch['voxel_size'],
#         )
#         self.add_module('dense_head', dense_head)
#         return dense_head

#     def _register_branch_grad_hooks(self):
#         scale_cfg = self.model_cfg.get('BRANCH_GRAD_SCALE', {})
#         for branch_name in ('cnn', 'trans'):
#             scale = float(scale_cfg.get(branch_name.upper(), scale_cfg.get(branch_name, 1.0)))
#             if abs(scale - 1.0) < 1e-12:
#                 continue

#             def _make_hook(s):
#                 def _hook(grad):
#                     if grad is None:
#                         return None
#                     return grad * s
#                 return _hook

#             n_hooked = 0
#             for name, param in self.named_parameters():
#                 if param.requires_grad and name.startswith(f'{branch_name}_'):
#                     param.register_hook(_make_hook(scale))
#                     n_hooked += 1
#             print(f'[CnnTransFusionDetector] {branch_name} grad scale={scale}, hooked={n_hooked}')

#     def forward(self, batch_dict):
#         cnn_dict = forward_bev_branch(self.cnn_branch, batch_dict)
#         trans_dict = forward_bev_branch(self.trans_branch, batch_dict)

#         batch_dict['spatial_features_2d'] = self.bev_fusion(
#             trans_dict['spatial_features_2d'],
#             cnn_dict['spatial_features_2d'],
#             student_levels=trans_dict.get('spatial_features_2d_levels', None),
#             historic_levels=cnn_dict.get('spatial_features_2d_levels', None),
#         )
#         batch_dict = self.dense_head(batch_dict)

#         if self.training:
#             loss, tb_dict, disp_dict = self.get_training_loss()
#             return {'loss': loss}, tb_dict, disp_dict

#         pred_dicts, recall_dicts = self.post_processing(batch_dict)
#         return pred_dicts, recall_dicts

#     def post_processing(self, batch_dict):
#         if 'final_box_dicts' not in batch_dict:
#             return super().post_processing(batch_dict)

#         post_process_cfg = self.model_cfg.POST_PROCESSING
#         final_pred_dict = batch_dict['final_box_dicts']
#         recall_dict = {}
#         for index in range(batch_dict['batch_size']):
#             recall_dict = self.generate_recall_record(
#                 box_preds=final_pred_dict[index]['pred_boxes'],
#                 recall_dict=recall_dict,
#                 batch_index=index,
#                 data_dict=batch_dict,
#                 thresh_list=post_process_cfg.RECALL_THRESH_LIST,
#             )

#         return final_pred_dict, recall_dict

#     def get_training_loss(self):
#         disp_dict = {}
#         loss_rpn, tb_dict = self.dense_head.get_loss()
#         tb_dict = {'loss_rpn': loss_rpn.item(), **tb_dict}
#         if hasattr(self.bev_fusion, 'get_debug_stats'):
#             for key, value in self.bev_fusion.get_debug_stats().items():
#                 tb_dict[key] = value.item() if hasattr(value, 'item') else value
#         return loss_rpn, tb_dict, disp_dict
