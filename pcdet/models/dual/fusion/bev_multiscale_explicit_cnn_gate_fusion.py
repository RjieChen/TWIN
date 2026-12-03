import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups
from .bev_multiscale_fusion import BevMultiScaleConcatFusion


class _GateReducer(nn.Sequential):
    """Projection and normalization used only to predict the gate."""

    def __init__(self, in_channels, out_channels, gn_groups):
        super().__init__(
            nn.Conv2d(int(in_channels), int(out_channels), kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(out_channels, gn_groups), int(out_channels)),
            nn.SiLU(inplace=True),
        )


class _ExplicitCnnSpatialGate(nn.Module):
    """Local/global gate with an exactly configurable initial value."""

    def __init__(
        self,
        in_channels,
        hidden_channels,
        kernel_size,
        gn_groups,
        max_scale=2.0,
        init_value=1.0,
    ):
        super().__init__()
        max_scale = float(max_scale)
        init_value = float(init_value)
        if max_scale <= 0 or not 0 < init_value < max_scale:
            raise ValueError(
                f'Expected 0 < GATE_INIT_VALUE < GATE_MAX_SCALE, got '
                f'{init_value} and {max_scale}'
            )

        hidden_channels = int(hidden_channels)
        padding = int(kernel_size) // 2
        self.max_scale = max_scale
        self.local_pre = nn.Sequential(
            nn.Conv2d(
                int(in_channels), hidden_channels, kernel_size=int(kernel_size),
                padding=padding, bias=False
            ),
            nn.GroupNorm(_pick_num_groups(hidden_channels, gn_groups), hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.local_out = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)
        self.global_pre = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(int(in_channels), hidden_channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.global_out = nn.Conv2d(hidden_channels, 1, kernel_size=1, bias=True)

        init_probability = init_value / max_scale
        init_bias = math.log(init_probability / (1.0 - init_probability))
        nn.init.zeros_(self.local_out.weight)
        nn.init.constant_(self.local_out.bias, init_bias)
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)

    def forward(self, x):
        local_logits = self.local_out(self.local_pre(x))
        global_logits = self.global_out(self.global_pre(x))
        return self.max_scale * torch.sigmoid(local_logits + global_logits)


class BevMultiScaleExplicitCnnGateFusion(BevMultiScaleConcatFusion):
    """Explicitly control only the CNN part of static multiscale fusion.

    The inherited projection and final 1x1 convolution are unchanged. The
    pre-normalization static output is decomposed exactly into a DSVT target
    contribution and a CNN contribution. Only the CNN contribution is gated:

        controlled = target + gate * cnn_delta

    A gate of one is therefore exactly equivalent to BEV_MULTI_SCALE, while a
    gate of zero removes the CNN contribution without modifying the DSVT path.
    """

    _GATE_MODES = {'SPATIAL', 'MEAN', 'IDENTITY', 'OFF'}
    _Q_MODES = {'NORMAL', 'BATCH_SHUFFLE', 'SPATIAL_SHUFFLE'}

    def __init__(
        self,
        *args,
        feature_reduced_channels=16,
        gate_hidden_channels=32,
        gate_kernel_size=3,
        gate_max_scale=2.0,
        gate_init_value=1.0,
        gate_init_seed=1666,
        inference_gate_mode='SPATIAL',
        inference_q_mode='NORMAL',
        q_ratio_clip=3.0,
        q_l1_clip=3.0,
        q_eps=1e-6,
        q_detach=True,
        q_shuffle_seed=666,
        debug_stats_interval=0,
        use_explicit_q=True,
        **kwargs,
    ):
        gate_gn_groups = int(kwargs.get('gn_groups_preferred', 32))
        super().__init__(*args, **kwargs)

        reduced = int(feature_reduced_channels)
        if reduced <= 0:
            raise ValueError('FEATURE_REDUCED_CHANNELS must be positive')
        self.gate_init_seed = int(gate_init_seed)
        global_rng_state = torch.random.get_rng_state()
        torch.manual_seed(self.gate_init_seed)
        self.target_reduce = _GateReducer(self.out_channels, reduced, gate_gn_groups)
        self.cnn_delta_reduce = _GateReducer(
            self.out_channels, reduced, gate_gn_groups
        )
        self.use_explicit_q = bool(use_explicit_q)
        self.explicit_gate = _ExplicitCnnSpatialGate(
            in_channels=reduced * 2 + (3 if self.use_explicit_q else 0),
            hidden_channels=gate_hidden_channels,
            kernel_size=gate_kernel_size,
            gn_groups=gate_gn_groups,
            max_scale=gate_max_scale,
            init_value=gate_init_value,
        )
        torch.random.set_rng_state(global_rng_state)

        self.inference_gate_mode = self._validate_mode(
            inference_gate_mode, self._GATE_MODES, 'gate'
        )
        self.inference_q_mode = self._validate_mode(
            inference_q_mode, self._Q_MODES, 'Q'
        )
        self.q_ratio_clip = float(q_ratio_clip)
        self.q_l1_clip = float(q_l1_clip)
        self.q_eps = float(q_eps)
        self.q_detach = bool(q_detach)
        self.q_shuffle_seed = int(q_shuffle_seed)
        self.debug_stats_interval = int(debug_stats_interval)
        self._forward_count = 0
        self.latest_debug_stats = {}

    @staticmethod
    def _validate_mode(mode, choices, label):
        mode = str(mode).upper()
        if mode not in choices:
            raise ValueError(
                f'Unsupported inference {label} mode {mode}; '
                f'expected one of {sorted(choices)}'
            )
        return mode

    def set_inference_gate_mode(self, mode):
        self.inference_gate_mode = self._validate_mode(
            mode, self._GATE_MODES, 'gate'
        )

    def set_inference_q_mode(self, mode):
        self.inference_q_mode = self._validate_mode(mode, self._Q_MODES, 'Q')

    def _prepare_projected_features(
        self, student_bev, historic_bev, student_levels, historic_levels
    ):
        student_levels = self._prepare_levels(
            student_levels, student_bev, self.student_level_channels, 'student'
        )
        historic_levels = self._prepare_levels(
            historic_levels, historic_bev, self.historic_level_channels, 'historic'
        )
        features = list(student_levels) + list(historic_levels)
        student_indices = list(range(len(student_levels)))
        if self.include_final_bev:
            student_indices.append(len(features))
            features.extend([student_bev, historic_bev])

        target_size = student_bev.shape[-2:]
        projected = []
        for projection, feature in zip(self.projections, features):
            if feature.shape[-2:] != target_size:
                feature = F.interpolate(
                    feature, size=target_size, mode='bilinear', align_corners=False
                )
            projected.append(projection(feature))
        return projected, student_indices

    def _target_linear_contribution(self, projected, student_indices):
        weight_chunks = self.fuse.weight.split(self.level_channels, dim=1)
        target = None
        for index in student_indices:
            contribution = F.conv2d(
                projected[index], weight_chunks[index], bias=None
            )
            target = contribution if target is None else target + contribution
        if self.fuse.bias is not None:
            target = target + self.fuse.bias.view(1, -1, 1, 1)
        return target

    def _compute_q(self, target, cnn_delta):
        eps = self.q_eps
        target_float = target.float()
        delta_float = cnn_delta.float()

        target_norm = torch.linalg.vector_norm(target_float, dim=1, keepdim=True)
        delta_norm = torch.linalg.vector_norm(delta_float, dim=1, keepdim=True)
        q_direction = (target_float * delta_float).sum(dim=1, keepdim=True)
        q_direction = q_direction / (target_norm * delta_norm + eps)
        valid = (target_norm > eps) & (delta_norm > eps)
        q_direction = torch.where(
            valid, q_direction, torch.zeros_like(q_direction)
        )

        target_rms = target_float.square().mean(dim=1, keepdim=True).sqrt()
        delta_rms = delta_float.square().mean(dim=1, keepdim=True).sqrt()
        q_ratio = torch.log((delta_rms + eps) / (target_rms + eps))
        q_ratio = q_ratio.clamp(-self.q_ratio_clip, self.q_ratio_clip)
        q_ratio = q_ratio / max(self.q_ratio_clip, eps)

        target_l1 = target_float.abs().mean(dim=1, keepdim=True)
        delta_l1 = delta_float.abs().mean(dim=1, keepdim=True)
        q_l1 = torch.log1p(delta_l1 / (target_l1 + eps))
        q_l1 = q_l1.clamp(0.0, self.q_l1_clip)
        q_l1 = q_l1 / max(self.q_l1_clip, eps)

        q = torch.cat([q_direction, q_ratio, q_l1], dim=1).to(target.dtype)
        return q.detach() if self.q_detach else q

    def _apply_q_mode(self, q, mode):
        if mode == 'NORMAL':
            return q
        if mode == 'BATCH_SHUFFLE':
            if q.shape[0] < 2:
                raise ValueError('BATCH_SHUFFLE requires batch size >= 2')
            return torch.roll(q, shifts=1, dims=0)

        generator = torch.Generator(device=q.device)
        generator.manual_seed(self.q_shuffle_seed)
        permutation = torch.randperm(
            q.shape[-2] * q.shape[-1], generator=generator, device=q.device
        )
        return q.flatten(2)[:, :, permutation].view_as(q)

    def _build_gate_input(self, target, cnn_delta, q_mode):
        """Build the gate-only representation without changing detector features."""
        inputs = [
            self.target_reduce(target),
            self.cnn_delta_reduce(cnn_delta),
        ]
        if self.use_explicit_q:
            inputs.append(self._apply_q_mode(self._compute_q(target, cnn_delta), q_mode))
        return torch.cat(inputs, dim=1)

    def _compute_cnn_delta(self, static_pre, target, projected, student_indices):
        """CNN contribution of the ordinary static multiscale fusion."""
        return static_pre - target

    @staticmethod
    def _compose_controlled_pre(static_pre, target, cnn_delta, gate):
        # This form preserves an exact static-fusion identity at gate == 1.
        return static_pre + (gate - 1.0) * cnn_delta

    @staticmethod
    def _mean_abs(x):
        return float(x.detach().float().abs().mean().item())

    def _should_record_stats(self):
        if not self.training:
            return True
        return (
            self.debug_stats_interval > 0
            and self._forward_count % self.debug_stats_interval == 0
        )

    def _record_stats(self, target, cnn_delta, gate):
        if not self._should_record_stats():
            self.latest_debug_stats = {}
            return
        with torch.no_grad():
            gate_float = gate.detach().float()
            controlled_cnn = gate * cnn_delta
            target_abs = max(self._mean_abs(target), 1e-12)
            self.latest_debug_stats = {
                'explicit_gate_mean': float(gate_float.mean().item()),
                'explicit_gate_std': float(gate_float.std(unbiased=False).item()),
                'explicit_gate_min': float(gate_float.min().item()),
                'explicit_gate_max': float(gate_float.max().item()),
                'explicit_target_mean_abs': self._mean_abs(target),
                'explicit_cnn_delta_mean_abs': self._mean_abs(cnn_delta),
                'explicit_controlled_cnn_mean_abs': self._mean_abs(controlled_cnn),
                'explicit_injection_ratio': self._mean_abs(controlled_cnn) / target_abs,
            }

    def get_debug_stats(self):
        return dict(self.latest_debug_stats)

    def forward(
        self,
        student_bev,
        historic_bev=None,
        *,
        student_levels=None,
        historic_levels=None,
    ):
        self._forward_count += 1
        if historic_bev is None:
            return student_bev

        projected, student_indices = self._prepare_projected_features(
            student_bev, historic_bev, student_levels, historic_levels
        )
        static_pre = self.fuse(torch.cat(projected, dim=1))
        target = self._target_linear_contribution(projected, student_indices)
        cnn_delta = self._compute_cnn_delta(
            static_pre, target, projected, student_indices
        )
        if target.shape != cnn_delta.shape:
            raise AssertionError(
                f'target/CNN contribution mismatch: {target.shape} '
                f'vs {cnn_delta.shape}'
            )

        gate_mode = 'SPATIAL' if self.training else self.inference_gate_mode
        q_mode = 'NORMAL' if self.training else self.inference_q_mode
        if gate_mode == 'IDENTITY':
            gate = target.new_ones((target.shape[0], 1, *target.shape[-2:]))
        elif gate_mode == 'OFF':
            gate = target.new_zeros((target.shape[0], 1, *target.shape[-2:]))
        else:
            gate_input = self._build_gate_input(target, cnn_delta, q_mode)
            gate = self.explicit_gate(gate_input)
            if gate_mode == 'MEAN':
                gate = gate.mean(dim=(2, 3), keepdim=True).expand_as(gate)

        controlled_pre = self._compose_controlled_pre(
            static_pre, target, cnn_delta, gate
        )
        self._record_stats(target, cnn_delta, gate)
        return self.post(self.gn_fused(controlled_pre))



class BevMultiScaleImplicitCnnGateFusion(BevMultiScaleExplicitCnnGateFusion):
    """CNN-only implicit spatial gate without hand-crafted compatibility Q.

    It sees only separately normalized/reduced DSVT target and CNN contribution
    features. Thus, compared with ``BEV_MULTI_SCALE_EXPLICIT_CNN_GATE``, the
    only removed input is the three-channel explicit Q descriptor.
    """

    def __init__(self, *args, **kwargs):
        kwargs.pop('use_explicit_q', None)
        super().__init__(*args, use_explicit_q=False, **kwargs)


class _CnnLevelScales(nn.Module):
    """Trainable per-level scalar container kept as a child module.

    The project's OneCycle optimizer flattens leaf child modules. Keeping the
    logits inside this child ensures they are included in that optimizer.
    """

    def __init__(self, num_levels, max_scale=2.0):
        super().__init__()
        self.max_scale = float(max_scale)
        self.logits = nn.Parameter(torch.zeros(int(num_levels)))

    def forward(self):
        return self.max_scale * torch.sigmoid(self.logits)


class BevMultiScaleCnnLevelSpatialGateFusion(BevMultiScaleImplicitCnnGateFusion):
    """Factorized CNN control: one shared spatial gate times per-level scalars.

    The DSVT contribution is always retained. For CNN multiscale contribution
    ``d_l`` and level scales ``a_l``, this module computes:

        target + spatial_gate * sum_l(a_l * d_l).

    Both the spatial gate and all level scales initialize to one, so its initial
    result is the ordinary static multiscale concat fusion exactly in intent.
    """

    def __init__(self, *args, cnn_level_gate_max_scale=2.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.cnn_level_gate_max_scale = float(cnn_level_gate_max_scale)
        if self.cnn_level_gate_max_scale <= 0:
            raise ValueError('CNN_LEVEL_GATE_MAX_SCALE must be positive')
        num_cnn_levels = len(self.historic_level_channels) + int(self.include_final_bev)
        if num_cnn_levels <= 0:
            raise ValueError('CNN level gate requires at least one CNN BEV level')
        # 2 * sigmoid(0) = 1 when max scale is 2, matching static fusion.
        # Keep logits in a child module so the repository optimizer includes them.
        self.cnn_level_gate = _CnnLevelScales(
            num_cnn_levels, max_scale=self.cnn_level_gate_max_scale
        )

    def _compute_cnn_delta(self, static_pre, target, projected, student_indices):
        student_index_set = set(student_indices)
        cnn_indices = [idx for idx in range(len(projected)) if idx not in student_index_set]
        if len(cnn_indices) != self.cnn_level_gate.logits.numel():
            raise RuntimeError(
                f'CNN level count mismatch: got {len(cnn_indices)}, expected '
                f'{self.cnn_level_gate.logits.numel()}'
            )

        weight_chunks = self.fuse.weight.split(self.level_channels, dim=1)
        level_scales = self.cnn_level_gate()
        cnn_delta = None
        for local_idx, projected_idx in enumerate(cnn_indices):
            contribution = F.conv2d(
                projected[projected_idx], weight_chunks[projected_idx], bias=None
            )
            contribution = contribution * level_scales[local_idx].view(1, 1, 1, 1)
            cnn_delta = contribution if cnn_delta is None else cnn_delta + contribution
        return cnn_delta

    def _record_stats(self, target, cnn_delta, gate):
        super()._record_stats(target, cnn_delta, gate)
        if self.latest_debug_stats:
            with torch.no_grad():
                scales = self.cnn_level_gate().detach()
                for index, scale in enumerate(scales):
                    self.latest_debug_stats[f'explicit_cnn_level_scale_{index}'] = float(
                        scale.item()
                    )

    @staticmethod
    def _compose_controlled_pre(static_pre, target, cnn_delta, gate):
        # ``cnn_delta`` already includes learned per-level scales.
        return target + gate * cnn_delta
