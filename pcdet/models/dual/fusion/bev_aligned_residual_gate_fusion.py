"""Aligned gated residual BEV fusion for CNN/DSVT dual branches."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups


def _make_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == 'silu':
        return nn.SiLU(inplace=True)
    if name == 'gelu':
        return nn.GELU()
    return nn.ReLU(inplace=True)


class CnnAlignmentNeck(nn.Module):
    """Translate CNN BEV features onto the DSVT BEV feature space."""

    def __init__(
        self,
        in_channels,
        out_channels,
        *,
        mid_channels: Optional[int] = None,
        gn_groups_preferred: int = 32,
        activation: str = 'relu',
        final_init: str = 'small',
    ):
        super().__init__()
        in_channels = int(in_channels)
        out_channels = int(out_channels)
        mid_channels = int(mid_channels or out_channels)
        act_name = str(activation)

        self.pre = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(mid_channels, gn_groups_preferred), mid_channels),
            _make_activation(act_name),
        )
        self.post = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_pick_num_groups(out_channels, gn_groups_preferred), out_channels),
            _make_activation(act_name),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=True),
        )
        self._init_final(final_init)

    def _init_final(self, init: str):
        final_conv = self.post[-1]
        init = str(init).lower()
        if init == 'zero':
            nn.init.zeros_(final_conv.weight)
            nn.init.zeros_(final_conv.bias)
        elif init == 'small':
            nn.init.normal_(final_conv.weight, mean=0.0, std=1e-3)
            nn.init.zeros_(final_conv.bias)

    def forward(self, cnn_bev, target_size):
        x = self.pre(cnn_bev)
        if x.shape[-2:] != target_size:
            x = F.interpolate(x, size=target_size, mode='bilinear', align_corners=False)
        return self.post(x)


class BevAlignedResidualGateFusion(nn.Module):
    """DSVT-dominant residual injection from an aligned CNN BEV prior.

    Formula:
        aligned = Align(CNN)
        delta = Delta([DSVT, aligned])
        gate = sigmoid(Gate([DSVT, aligned, delta]))
        out = DSVT + alpha * gate * delta
    """

    def __init__(
        self,
        student_channels,
        historic_channels,
        out_channels,
        *,
        align_mid_channels: Optional[int] = None,
        delta_hidden_channels: Optional[int] = None,
        gate_hidden_channels: int = 64,
        gate_channels: Optional[int] = None,
        residual_scale_init: float = 0.05,
        learnable_residual_scale: bool = True,
        max_inject_ratio: Optional[float] = None,
        gate_init_bias: float = -2.0,
        zero_init_delta: bool = True,
        align_final_init: str = 'small',
        gn_groups_preferred: int = 32,
        activation: str = 'relu',
    ):
        super().__init__()
        self.student_channels = int(student_channels)
        self.historic_channels = int(historic_channels)
        self.out_channels = int(out_channels)
        gate_channels = int(1 if gate_channels is None else gate_channels)
        if gate_channels not in (1, self.out_channels):
            raise ValueError(f'gate_channels must be 1 or {self.out_channels}, got {gate_channels}')

        act_name = str(activation)
        self.student_proj = (
            nn.Identity()
            if self.student_channels == self.out_channels
            else nn.Conv2d(self.student_channels, self.out_channels, kernel_size=1, bias=False)
        )
        self.align = CnnAlignmentNeck(
            self.historic_channels,
            self.out_channels,
            mid_channels=align_mid_channels,
            gn_groups_preferred=gn_groups_preferred,
            activation=act_name,
            final_init=align_final_init,
        )

        delta_hidden_channels = int(delta_hidden_channels or self.out_channels)
        self.delta = nn.Sequential(
            nn.Conv2d(self.out_channels * 2, delta_hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_pick_num_groups(delta_hidden_channels, gn_groups_preferred), delta_hidden_channels),
            _make_activation(act_name),
            nn.Conv2d(delta_hidden_channels, self.out_channels, kernel_size=3, padding=1, bias=True),
        )
        if bool(zero_init_delta):
            nn.init.zeros_(self.delta[-1].weight)
            nn.init.zeros_(self.delta[-1].bias)

        gate_hidden_channels = int(gate_hidden_channels)
        self.gate = nn.Sequential(
            nn.Conv2d(self.out_channels * 3, gate_hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(gate_hidden_channels, gn_groups_preferred), gate_hidden_channels),
            _make_activation(act_name),
            nn.Conv2d(gate_hidden_channels, gate_channels, kernel_size=3, padding=1, bias=True),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.constant_(self.gate[-1].bias, float(gate_init_bias))

        scale = torch.tensor(float(residual_scale_init), dtype=torch.float32)
        if bool(learnable_residual_scale):
            self.residual_scale = nn.Parameter(scale)
        else:
            self.register_buffer('residual_scale', scale)
        self.max_inject_ratio = None if max_inject_ratio is None else float(max_inject_ratio)

    def _set_debug_stats(self, student, aligned=None, delta=None, gate=None,
                         raw_residual=None, residual=None, cap_scale=None):
        student_abs = student.detach().abs().mean().clamp_min(1e-6)
        stats = {
            'fusion_residual_scale': self.residual_scale.detach(),
            'fusion_student_norm': student.detach().norm(),
            'fusion_student_mean_abs': student_abs,
        }
        if aligned is not None:
            stats['fusion_aligned_norm'] = aligned.detach().norm()
            stats['fusion_aligned_mean_abs'] = aligned.detach().abs().mean()
        if delta is not None:
            stats['fusion_delta_norm'] = delta.detach().norm()
            stats['fusion_delta_mean_abs'] = delta.detach().abs().mean()
        if gate is not None:
            stats['fusion_gate_mean'] = gate.detach().mean()
            stats['fusion_gate_min'] = gate.detach().min()
            stats['fusion_gate_max'] = gate.detach().max()
        if raw_residual is not None:
            raw_abs = raw_residual.detach().abs().mean()
            stats['fusion_raw_residual_mean_abs'] = raw_abs
            stats['fusion_raw_inject_ratio'] = raw_abs / student_abs
        if residual is not None:
            res_abs = residual.detach().abs().mean()
            stats['fusion_residual_mean_abs'] = res_abs
            stats['fusion_inject_ratio'] = res_abs / student_abs
        if cap_scale is not None:
            stats['fusion_cap_scale_mean'] = cap_scale.detach().mean()
            stats['fusion_cap_scale_min'] = cap_scale.detach().min()
        self._debug_stats = stats

    def get_debug_stats(self):
        return getattr(self, '_debug_stats', {})

    def forward(self, student_bev, historic_bev=None, **kwargs):
        student = self.student_proj(student_bev)
        if historic_bev is None:
            self._set_debug_stats(student)
            return student

        aligned = self.align(historic_bev, student.shape[-2:])
        delta = self.delta(torch.cat([student, aligned], dim=1))
        gate = torch.sigmoid(self.gate(torch.cat([student, aligned, delta], dim=1)))
        raw_residual = self.residual_scale * gate * delta
        residual = raw_residual
        cap_scale = None
        if self.max_inject_ratio is not None and self.max_inject_ratio > 0:
            student_scale = student.detach().abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            residual_scale = raw_residual.detach().abs().mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-6)
            max_residual_scale = student_scale * self.max_inject_ratio
            cap_scale = torch.clamp(max_residual_scale / residual_scale, max=1.0)
            residual = raw_residual * cap_scale
        self._set_debug_stats(
            student, aligned=aligned, delta=delta, gate=gate,
            raw_residual=raw_residual, residual=residual, cap_scale=cap_scale,
        )
        return student + residual
