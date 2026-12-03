"""Spatial level-gated multi-scale BEV fusion for dual CNN/Transformer branches."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups
from .bev_multiscale_fusion import BevMultiScaleConcatFusion


class SpatialLevelGate(nn.Module):
    """Predict one BEV-space gate map for each projected feature level.

    The final conv is zero-initialized, so with max_scale=2 the initial gate is
    exactly 1.0 everywhere. This keeps the initial behavior close to plain
    multi-scale concat and lets training learn spatially varying level weights.
    """

    def __init__(
        self,
        in_channels,
        num_levels,
        hidden_channels=64,
        kernel_size=3,
        max_scale=2.0,
        gn_groups_preferred=32,
    ):
        super().__init__()
        self.num_levels = int(num_levels)
        self.max_scale = float(max_scale)
        hidden_channels = int(hidden_channels)
        kernel_size = int(kernel_size)
        padding = kernel_size // 2

        self.net = nn.Sequential(
            nn.Conv2d(int(in_channels), hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(hidden_channels, gn_groups_preferred), hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, self.num_levels, kernel_size=kernel_size, padding=padding, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        gates = self.max_scale * torch.sigmoid(self.net(x))
        return gates


class BevMultiScaleSpatialGateFusion(BevMultiScaleConcatFusion):
    """Project BEV levels, apply spatial per-level gates, concat, and fuse."""

    def __init__(
        self,
        *args,
        spatial_gate_hidden_channels=64,
        spatial_gate_kernel_size=3,
        spatial_gate_max_scale=2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        fused_in = self.level_channels * len(self.projections)
        self.spatial_level_gate = SpatialLevelGate(
            fused_in,
            len(self.projections),
            hidden_channels=spatial_gate_hidden_channels,
            kernel_size=spatial_gate_kernel_size,
            max_scale=spatial_gate_max_scale,
        )

    def forward(
        self,
        student_bev,
        historic_bev=None,
        *,
        student_levels=None,
        historic_levels=None,
    ):
        if historic_bev is None:
            return student_bev

        target_size = student_bev.shape[-2:]
        student_levels = self._prepare_levels(
            student_levels, student_bev, self.student_level_channels, 'student'
        )
        historic_levels = self._prepare_levels(
            historic_levels, historic_bev, self.historic_level_channels, 'historic'
        )

        feats = list(student_levels) + list(historic_levels)
        if self.include_final_bev:
            feats += [student_bev, historic_bev]

        outs = []
        for proj, feat in zip(self.projections, feats):
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            outs.append(proj(feat))

        x = torch.cat(outs, dim=1)
        gates = self.spatial_level_gate(x)
        gated_outs = [feat * gates[:, i:i + 1] for i, feat in enumerate(outs)]
        x = torch.cat(gated_outs, dim=1)
        x = self.fuse(x)
        x = self.gn_fused(x)
        return self.post(x)
