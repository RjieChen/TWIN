"""SE-enhanced multi-scale BEV fusion for dual CNN/Transformer branches."""

import torch
import torch.nn as nn

from .bev_multiscale_fusion import BevMultiScaleConcatFusion


class ChannelAttention(nn.Module):
    """Lightweight SE-style channel attention for concatenated BEV levels."""

    def __init__(self, channels, reduction=8, min_channels=16):
        super().__init__()
        channels = int(channels)
        hidden = max(int(channels // int(reduction)), int(min_channels))
        hidden = min(hidden, channels)
        self.net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.net(x)


class BevMultiScaleSEFusion(BevMultiScaleConcatFusion):
    """Same as BevMultiScaleConcatFusion, with SE after concat and before 1x1 fusion."""

    def __init__(
        self,
        *args,
        ca_reduction=8,
        ca_min_channels=16,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        fused_in = self.level_channels * len(self.projections)
        self.channel_attention = ChannelAttention(
            fused_in, reduction=ca_reduction, min_channels=ca_min_channels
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
                import torch.nn.functional as F
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            outs.append(proj(feat))

        x = torch.cat(outs, dim=1)
        x = self.channel_attention(x)
        x = self.fuse(x)
        x = self.gn_fused(x)
        return self.post(x)
