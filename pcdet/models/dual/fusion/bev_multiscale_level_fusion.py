"""Level-wise gated multi-scale BEV fusion for dual CNN/Transformer branches."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_multiscale_fusion import BevMultiScaleConcatFusion


class LevelWiseGate(nn.Module):
    """One lightweight scalar gate per projected BEV level.

    The gates are initialized as identity: gate = max_scale * sigmoid(0) = 1.0
    when max_scale=2. This keeps the initial behavior close to plain
    multi-scale concat while still allowing each level to be down/up-weighted.
    """

    def __init__(self, num_levels, max_scale=2.0):
        super().__init__()
        self.num_levels = int(num_levels)
        self.max_scale = float(max_scale)
        self.logits = nn.Parameter(torch.zeros(self.num_levels))

    def forward(self, feats):
        if len(feats) != self.num_levels:
            raise RuntimeError(f'Level gate got {len(feats)} features, expected {self.num_levels}')
        gates = self.max_scale * torch.sigmoid(self.logits)
        return [feat * gates[i].view(1, 1, 1, 1) for i, feat in enumerate(feats)]


class BevMultiScaleLevelGateFusion(BevMultiScaleConcatFusion):
    """Project BEV levels, apply one learnable gate per level, concat, and fuse."""

    def __init__(
        self,
        *args,
        level_gate_max_scale=2.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.level_gate = LevelWiseGate(len(self.projections), max_scale=level_gate_max_scale)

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

        outs = self.level_gate(outs)
        x = torch.cat(outs, dim=1)
        x = self.fuse(x)
        x = self.gn_fused(x)
        return self.post(x)
