"""Class-specific branch-level BEV fusion."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups


class BevClassSpecificFusion(nn.Module):
    """Per-class spatial alpha gate between CNN and transformer BEV branches.

    Each class owns an independent gate and a small fuse layer. The module
    returns per-class BEV features stacked along the channel dimension:
    ``(B, num_classes * out_channels_per_class, H, W)``.
    """

    def __init__(
        self,
        student_level_channels,
        historic_level_channels,
        out_channels,
        num_classes,
        *,
        level_channels=64,
        gn_groups_preferred=32,
        relu_after_fuse=True,
        gate_init_bias=0.0,
        gate_hidden_channels=None,
        include_final_bev=False,
        student_final_channels=None,
        historic_final_channels=None,
        gather_stats=True,
    ):
        super().__init__()
        self.student_level_channels = [int(x) for x in student_level_channels]
        self.historic_level_channels = [int(x) for x in historic_level_channels]
        self.num_classes = int(num_classes)
        self.out_channels_per_class = int(out_channels)
        self.out_channels = self.out_channels_per_class * self.num_classes
        self.level_channels = int(level_channels)
        self.include_final_bev = bool(include_final_bev)
        self.gate_hidden_channels = int(gate_hidden_channels or level_channels)
        self.gather_stats = bool(gather_stats)

        self.cnn_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, self.level_channels, kernel_size=1, bias=True),
                nn.GroupNorm(
                    _pick_num_groups(self.level_channels, gn_groups_preferred),
                    self.level_channels,
                ),
                nn.ReLU(inplace=True),
            )
            for ch in self.historic_level_channels
        ])
        self.trans_projs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, self.level_channels, kernel_size=1, bias=True),
                nn.GroupNorm(
                    _pick_num_groups(self.level_channels, gn_groups_preferred),
                    self.level_channels,
                ),
                nn.ReLU(inplace=True),
            )
            for ch in self.student_level_channels
        ])

        if self.include_final_bev:
            if student_final_channels is None or historic_final_channels is None:
                raise ValueError('final channels required when include_final_bev=True')
            self.cnn_final_proj = nn.Sequential(
                nn.Conv2d(int(historic_final_channels), self.level_channels, 1, bias=True),
                nn.GroupNorm(
                    _pick_num_groups(self.level_channels, gn_groups_preferred),
                    self.level_channels,
                ),
                nn.ReLU(inplace=True),
            )
            self.trans_final_proj = nn.Sequential(
                nn.Conv2d(int(student_final_channels), self.level_channels, 1, bias=True),
                nn.GroupNorm(
                    _pick_num_groups(self.level_channels, gn_groups_preferred),
                    self.level_channels,
                ),
                nn.ReLU(inplace=True),
            )
            n_cnn_levels = len(self.historic_level_channels) + 1
            n_trans_levels = len(self.student_level_channels) + 1
        else:
            n_cnn_levels = len(self.historic_level_channels)
            n_trans_levels = len(self.student_level_channels)

        self.cnn_concat_ch = n_cnn_levels * self.level_channels
        self.trans_concat_ch = n_trans_levels * self.level_channels
        gate_in_ch = self.cnn_concat_ch + self.trans_concat_ch

        self.gate_nets = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(gate_in_ch, self.gate_hidden_channels, 1, bias=False),
                nn.GroupNorm(
                    _pick_num_groups(self.gate_hidden_channels, gn_groups_preferred),
                    self.gate_hidden_channels,
                ),
                nn.ReLU(inplace=True),
                nn.Conv2d(self.gate_hidden_channels, 1, 1, bias=True),
            )
            for _ in range(self.num_classes)
        ])
        for gate in self.gate_nets:
            nn.init.constant_(gate[-1].bias, float(gate_init_bias))

        fuse_in_ch = self.cnn_concat_ch + self.trans_concat_ch
        self.class_fuse = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(fuse_in_ch, self.out_channels_per_class, 1, bias=True),
                nn.GroupNorm(
                    _pick_num_groups(self.out_channels_per_class, gn_groups_preferred),
                    self.out_channels_per_class,
                ),
                nn.ReLU(inplace=True) if relu_after_fuse else nn.Identity(),
            )
            for _ in range(self.num_classes)
        ])

        self.latest_alpha = None
        self.latest_gate_input = None
        self.latest_gtcenter_sampling = None

    @staticmethod
    def _resize_to_target(feats, target_size):
        return [
            F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
            if f.shape[-2:] != target_size else f
            for f in feats
        ]

    @staticmethod
    def _prepare_levels(levels, final_bev, expected_channels, branch_name):
        if levels is None:
            levels = [final_bev]
        elif torch.is_tensor(levels):
            levels = [levels]
        elif len(levels) == 0:
            levels = [final_bev]
        if len(levels) != len(expected_channels):
            raise RuntimeError(
                f'{branch_name} BEV levels mismatch: got {len(levels)}, '
                f'expected {len(expected_channels)}. Check BACKBONE_2D.NUM_UPSAMPLE_FILTERS '
                f'and spatial_features_2d_levels exposure.'
            )
        for i, (feat, ch) in enumerate(zip(levels, expected_channels)):
            if feat.shape[1] != ch:
                raise RuntimeError(f'{branch_name} level {i} channels {feat.shape[1]} != configured {ch}')
        return list(levels)

    def forward(
        self,
        student_bev,
        historic_bev=None,
        *,
        student_levels=None,
        historic_levels=None,
    ):
        if historic_bev is None:
            raise RuntimeError('BevClassSpecificFusion requires both CNN and TRANS BEV inputs.')

        target_size = student_bev.shape[-2:]
        student_levels = self._prepare_levels(
            student_levels, student_bev, self.student_level_channels, 'student'
        )
        historic_levels = self._prepare_levels(
            historic_levels, historic_bev, self.historic_level_channels, 'historic'
        )
        student_levels = self._resize_to_target(student_levels, target_size)
        historic_levels = self._resize_to_target(historic_levels, target_size)

        cnn_feats = [proj(feat) for proj, feat in zip(self.cnn_projs, historic_levels)]
        trans_feats = [proj(feat) for proj, feat in zip(self.trans_projs, student_levels)]
        if self.include_final_bev:
            cnn_feats.append(self.cnn_final_proj(
                F.interpolate(historic_bev, size=target_size, mode='bilinear', align_corners=False)
            ))
            trans_feats.append(self.trans_final_proj(student_bev))

        cnn_concat = torch.cat(cnn_feats, dim=1)
        trans_concat = torch.cat(trans_feats, dim=1)
        gate_input = torch.cat([cnn_concat, trans_concat], dim=1)

        outs = []
        alphas_for_cache = {} if self.gather_stats else None
        for cls_idx in range(self.num_classes):
            alpha = torch.sigmoid(self.gate_nets[cls_idx](gate_input))
            weighted_cnn = alpha * cnn_concat
            weighted_trans = (1.0 - alpha) * trans_concat
            fused = self.class_fuse[cls_idx](torch.cat([weighted_cnn, weighted_trans], dim=1))
            outs.append(fused)
            if self.gather_stats:
                alphas_for_cache[cls_idx] = alpha.detach()

        if self.gather_stats:
            self.latest_alpha = alphas_for_cache
            self.latest_gate_input = gate_input.detach()

        return torch.cat(outs, dim=1)

    def get_gate_bias_stats(self):
        with torch.no_grad():
            stats = {}
            for cls_idx, gate in enumerate(self.gate_nets):
                bias = float(gate[-1].bias.item())
                sig = 1.0 / (1.0 + math.exp(-bias))
                stats[f'csbf/class_{cls_idx}_gate_bias'] = bias
                stats[f'csbf/class_{cls_idx}_gate_bias_sigmoid'] = sig
            return stats

    def get_alpha_global_stats(self):
        if self.latest_alpha is None:
            return {}
        with torch.no_grad():
            stats = {}
            for cls_idx, alpha in self.latest_alpha.items():
                stats[f'csbf/class_{cls_idx}_alpha_global_mean'] = float(alpha.mean())
                stats[f'csbf/class_{cls_idx}_alpha_global_std'] = float(alpha.std())
            return stats

    def get_latest_gtcenter_sampling_debug(self):
        return dict(self.latest_gtcenter_sampling or {})

    def sample_alpha_at_gt_centers(
        self,
        batch_dict,
        point_cloud_range,
        class_id_to_idx=None,
    ):
        """Sample per-class alpha at GT center BEV-pixel locations."""
        if self.latest_alpha is None:
            return {}
        if class_id_to_idx is None:
            class_id_to_idx = {1: 0, 2: 1, 3: 2}

        pc_x_min, pc_y_min = float(point_cloud_range[0]), float(point_cloud_range[1])
        pc_x_max, pc_y_max = float(point_cloud_range[3]), float(point_cloud_range[4])
        bev_x_span = max(pc_x_max - pc_x_min, 1e-6)
        bev_y_span = max(pc_y_max - pc_y_min, 1e-6)

        sample_alpha = next(iter(self.latest_alpha.values()))
        h, w = sample_alpha.shape[-2:]
        gt_boxes = batch_dict.get('gt_boxes', None)
        if gt_boxes is None:
            return {}

        per_class_values = {cls_idx: [] for cls_idx in range(self.num_classes)}
        per_class_counts = {cls_idx: 0 for cls_idx in range(self.num_classes)}
        sampled_i = []
        sampled_j = []

        batch_size = gt_boxes.shape[0]
        for batch_idx in range(batch_size):
            boxes_b = gt_boxes[batch_idx]
            valid_mask = boxes_b[:, -1] > 0
            for obj in boxes_b[valid_mask]:
                cx, cy = float(obj[0]), float(obj[1])
                cls_id = int(obj[-1].item())
                cls_idx = class_id_to_idx.get(cls_id, -1)
                if cls_idx < 0 or cls_idx >= self.num_classes:
                    continue
                i = int((cx - pc_x_min) / bev_x_span * w)
                j = int((cy - pc_y_min) / bev_y_span * h)
                if 0 <= i < w and 0 <= j < h:
                    per_class_values[cls_idx].append(
                        float(self.latest_alpha[cls_idx][batch_idx, 0, j, i].item())
                    )
                    per_class_counts[cls_idx] += 1
                    sampled_i.append(i)
                    sampled_j.append(j)

        self.latest_gtcenter_sampling = {
            'alpha_map_h': int(h),
            'alpha_map_w': int(w),
            'point_cloud_range': [float(x) for x in point_cloud_range],
            'valid_sample_count': int(len(sampled_i)),
            'i_min': int(min(sampled_i)) if sampled_i else None,
            'i_max': int(max(sampled_i)) if sampled_i else None,
            'j_min': int(min(sampled_j)) if sampled_j else None,
            'j_max': int(max(sampled_j)) if sampled_j else None,
        }

        with torch.no_grad():
            stats = {}
            for cls_idx in range(self.num_classes):
                count = per_class_counts[cls_idx]
                if count > 0:
                    vals = per_class_values[cls_idx]
                    stats[f'csbf/class_{cls_idx}_alpha_gtcenter_mean'] = sum(vals) / count
                    stats[f'csbf/class_{cls_idx}_alpha_gtcenter_count'] = float(count)
            for i in range(self.num_classes):
                for j in range(i + 1, self.num_classes):
                    if per_class_counts[i] > 0 and per_class_counts[j] > 0:
                        mean_i = sum(per_class_values[i]) / per_class_counts[i]
                        mean_j = sum(per_class_values[j]) / per_class_counts[j]
                        stats[f'csbf/alpha_gtcenter_diff_{i}_minus_{j}'] = mean_i - mean_j
            return stats
