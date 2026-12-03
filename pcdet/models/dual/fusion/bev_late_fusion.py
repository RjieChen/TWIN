"""BEV late fusion modules for dual-branch detectors."""
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _pick_num_groups(num_channels: int, preferred: int = 32) -> int:
    num_channels = int(num_channels)
    preferred = min(int(preferred), num_channels)
    for g in range(preferred, 0, -1):
        if num_channels % g == 0:
            return max(1, g)
    return 1


class BevLateConcatFusion(nn.Module):
    """Align BEV maps spatially, concatenate, then project back to the student width."""

    def __init__(
        self,
        student_channels,
        historic_channels,
        out_channels,
        *,
        branch_gn: bool = True,
        branch_gn_modern: Optional[bool] = None,
        branch_gn_historic: Optional[bool] = None,
        fused_gn: bool = True,
        gn_groups_preferred: int = 32,
        relu_after_fuse: bool = True,
        use_bn: bool = False,
    ):
        super().__init__()
        self.student_channels = int(student_channels)
        self.historic_channels = int(historic_channels)
        self.out_channels = int(out_channels)

        bgm = bool(branch_gn) if branch_gn_modern is None else bool(branch_gn_modern)
        bgh = bool(branch_gn) if branch_gn_historic is None else bool(branch_gn_historic)

        in_ch = self.student_channels + self.historic_channels
        self.fuse_conv = nn.Conv2d(in_ch, self.out_channels, kernel_size=1, bias=True)

        self._use_legacy_bn = bool(use_bn) and not (bgm or bgh or fused_gn)
        if self._use_legacy_bn:
            self.gn_modern = None
            self.gn_historic = None
            self.gn_fused = None
            post = [nn.BatchNorm2d(self.out_channels, eps=1e-3, momentum=0.01)]
            if relu_after_fuse:
                post.append(nn.ReLU(inplace=True))
            self._post = nn.Sequential(*post)
            return

        gs = _pick_num_groups(self.student_channels, gn_groups_preferred)
        gh = _pick_num_groups(self.historic_channels, gn_groups_preferred)
        gf = _pick_num_groups(self.out_channels, gn_groups_preferred)

        self.gn_modern = nn.GroupNorm(gs, self.student_channels) if bgm else None
        self.gn_historic = nn.GroupNorm(gh, self.historic_channels) if bgh else None
        self.gn_fused = nn.GroupNorm(gf, self.out_channels) if fused_gn else None
        self._post = nn.ReLU(inplace=True) if relu_after_fuse else nn.Identity()

    def forward(self, student_bev, historic_bev=None, **kwargs):
        if historic_bev is None:
            return student_bev

        if historic_bev.shape[-2:] != student_bev.shape[-2:]:
            historic_bev = F.interpolate(
                historic_bev,
                size=student_bev.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )

        if self._use_legacy_bn:
            x = torch.cat([student_bev, historic_bev], dim=1)
            x = self.fuse_conv(x)
            return self._post(x)

        s = self.gn_modern(student_bev) if self.gn_modern is not None else student_bev
        h = self.gn_historic(historic_bev) if self.gn_historic is not None else historic_bev
        x = torch.cat([s, h], dim=1)
        x = self.fuse_conv(x)
        if self.gn_fused is not None:
            x = self.gn_fused(x)
        return self._post(x)
