"""Multi-scale BEV fusion for dual CNN/Transformer branches."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups


class BevMultiScaleConcatFusion(nn.Module):
    """Project all available BEV neck levels, resize to student BEV, concat, and fuse.

    The module consumes the deblock outputs exposed as ``spatial_features_2d_levels``
    by the BEV backbones. These levels are already the natural FPN-style features
    used to construct each branch's final ``spatial_features_2d``.
    """

    def __init__(
        self,
        student_level_channels,
        historic_level_channels,
        out_channels,
        *,
        level_channels=64,
        gn_groups_preferred=32,
        relu_after_fuse=True,
        include_final_bev=False,
        student_final_channels=None,
        historic_final_channels=None,
    ):
        super().__init__()
        self.student_level_channels = [int(x) for x in student_level_channels]
        self.historic_level_channels = [int(x) for x in historic_level_channels]
        self.out_channels = int(out_channels)
        self.level_channels = int(level_channels)
        self.include_final_bev = bool(include_final_bev)

        in_channels = list(self.student_level_channels) + list(self.historic_level_channels)
        if self.include_final_bev:
            if student_final_channels is None or historic_final_channels is None:
                raise ValueError('final channels must be provided when include_final_bev=True')
            in_channels += [int(student_final_channels), int(historic_final_channels)]

        self.projections = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(ch, self.level_channels, kernel_size=1, bias=True),
                nn.GroupNorm(_pick_num_groups(self.level_channels, gn_groups_preferred), self.level_channels),
                nn.ReLU(inplace=True),
            )
            for ch in in_channels
        ])
        fused_in = self.level_channels * len(in_channels)
        self.fuse = nn.Conv2d(fused_in, self.out_channels, kernel_size=1, bias=True)
        self.gn_fused = nn.GroupNorm(_pick_num_groups(self.out_channels, gn_groups_preferred), self.out_channels)
        self.post = nn.ReLU(inplace=True) if relu_after_fuse else nn.Identity()

    def _prepare_levels(self, levels, final_bev, expected_channels, branch_name):
        if not levels:
            levels = [final_bev]
        if len(levels) != len(expected_channels):
            raise RuntimeError(
                f'{branch_name} BEV levels mismatch: got {len(levels)}, expected {len(expected_channels)}. '
                f'Check BACKBONE_2D.NUM_UPSAMPLE_FILTERS and spatial_features_2d_levels exposure.'
            )
        for i, (feat, ch) in enumerate(zip(levels, expected_channels)):
            if feat.shape[1] != ch:
                raise RuntimeError(f'{branch_name} level {i} channels {feat.shape[1]} != configured {ch}')
        return levels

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
        x = self.fuse(x)
        x = self.gn_fused(x)
        return self.post(x)
