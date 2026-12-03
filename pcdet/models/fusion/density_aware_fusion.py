"""Spatially Adaptive Residual Gated Fusion (SARGF) in BEV."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatiallyAdaptiveResidualGatedFusion(nn.Module):
    """``fused = out_proj(S + sigmoid(Conv3x3([S,T])) * T)`` with bilinear teacher resize."""

    def __init__(
        self,
        student_channels,
        teacher_channels,
        fusion_dim=256,
        use_norm_on_proj=False,
    ):
        super().__init__()
        self.fusion_dim = fusion_dim

        def _proj(in_c):
            layers = [nn.Conv2d(in_c, fusion_dim, kernel_size=1, bias=not use_norm_on_proj)]
            if use_norm_on_proj:
                layers.append(nn.BatchNorm2d(fusion_dim, eps=1e-3, momentum=0.01))
            return nn.Sequential(*layers)

        self.student_proj = _proj(student_channels)
        self.teacher_proj = _proj(teacher_channels)
        self.gate_conv = nn.Conv2d(fusion_dim * 2, 1, kernel_size=3, padding=1, bias=True)
        if self.gate_conv.bias is not None:
            nn.init.constant_(self.gate_conv.bias, -2.0)
        self.out_proj = nn.Conv2d(fusion_dim, student_channels, kernel_size=1, bias=True)

    def forward(self, student_bev, teacher_bev=None):
        """
        Args:
            student_bev: (B, Cs, Hs, Ws)
            teacher_bev: (B, Ct, Ht, Wt) or None (inference / ablation without teacher)
        """
        S = self.student_proj(student_bev)
        if teacher_bev is None:
            return self.out_proj(S)

        if teacher_bev.shape[-2:] != student_bev.shape[-2:]:
            teacher_bev = F.interpolate(
                teacher_bev,
                size=student_bev.shape[-2:],
                mode='bilinear',
                align_corners=False,
            )
        T = self.teacher_proj(teacher_bev.detach())
        gate = torch.sigmoid(self.gate_conv(torch.cat([S, T], dim=1)))
        fused = S + gate * T
        return self.out_proj(fused)
