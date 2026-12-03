"""Residual gated multi-scale BEV fusion for dual-branch BEV features."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .bev_late_fusion import _pick_num_groups
from .bev_multiscale_fusion import BevMultiScaleConcatFusion


class ResidualSpatialGate(nn.Module):
    """Predict a BEV gate for residual source-prior injection.

    The gate receives the current student BEV and the multi-scale fusion delta.
    Its last layer is zero-initialized so the initial sigmoid gate is spatially
    neutral.  A small residual scale keeps early training close to the target
    representation.
    """

    def __init__(
        self,
        in_channels,
        hidden_channels=64,
        kernel_size=3,
        gn_groups_preferred=32,
        gate_channels=1,
        init_bias=0.0,
    ):
        super().__init__()
        hidden_channels = int(hidden_channels)
        kernel_size = int(kernel_size)
        padding = kernel_size // 2
        gate_channels = int(gate_channels)

        self.net = nn.Sequential(
            nn.Conv2d(int(in_channels), hidden_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(hidden_channels, gn_groups_preferred), hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, gate_channels, kernel_size=kernel_size, padding=padding, bias=True),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, float(init_bias))

    def forward(self, x):
        return torch.sigmoid(self.net(x))


class BevMultiScaleResidualGateFusion(BevMultiScaleConcatFusion):
    """Inject multi-scale dual-branch features as a gated residual delta.

    Formula:
        delta = MultiScaleFusion(target levels, prior levels)
        gate = sigmoid(Conv([target_bev, delta]))
        fused = target_bev + residual_scale * gate * delta

    This keeps the target-domain BEV as the main path while allowing the prior
    branch and multi-scale context to act as a selective source correction.
    """

    def __init__(
        self,
        *args,
        residual_gate_hidden_channels=64,
        residual_gate_kernel_size=3,
        residual_scale_init=0.1,
        learnable_residual_scale=True,
        gate_channels=1,
        gate_init_bias=0.0,
        fixed_gate=False,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.gate_channels = int(gate_channels)
        if self.gate_channels not in (1, self.out_channels):
            raise ValueError(
                f'gate_channels must be 1 or out_channels ({self.out_channels}), got {self.gate_channels}'
            )
        self.fixed_gate = bool(fixed_gate)
        self.residual_gate = None if self.fixed_gate else ResidualSpatialGate(
            self.out_channels * 2,
            hidden_channels=residual_gate_hidden_channels,
            kernel_size=residual_gate_kernel_size,
            gn_groups_preferred=kwargs.get('gn_groups_preferred', 32),
            gate_channels=self.gate_channels,
            init_bias=gate_init_bias,
        )
        scale = torch.tensor(float(residual_scale_init), dtype=torch.float32)
        if bool(learnable_residual_scale):
            self.residual_scale = nn.Parameter(scale)
        else:
            self.register_buffer('residual_scale', scale)

    def _prepare_target_prior(self, student_bev, historic_bev, student_levels, historic_levels):
        """Prepare exactly the projected multi-scale tensors consumed by delta.

        E3 reuses the returned per-branch lists for its gate inputs, so target
        and prior diagnostics cannot drift from the actual delta source path.
        """
        target_size = student_bev.shape[-2:]
        student_levels = self._prepare_levels(
            student_levels, student_bev, self.student_level_channels, 'student'
        )
        historic_levels = self._prepare_levels(
            historic_levels, historic_bev, self.historic_level_channels, 'historic'
        )
        num_student = len(student_levels)
        num_historic = len(historic_levels)

        feats = list(student_levels) + list(historic_levels)
        if self.include_final_bev:
            feats += [student_bev, historic_bev]

        projected = []
        for proj, feat in zip(self.projections, feats):
            if feat.shape[-2:] != target_size:
                feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=False)
            projected.append(proj(feat))

        target_features = list(projected[:num_student])
        prior_features = list(projected[num_student:num_student + num_historic])
        if self.include_final_bev:
            target_features.append(projected[-2])
            prior_features.append(projected[-1])
        return {
            'all_features': projected,
            'target_features': target_features,
            'prior_features': prior_features,
        }

    def _compute_delta_from_prepared(self, prepared):
        x = torch.cat(prepared['all_features'], dim=1)
        delta = self.fuse(x)
        delta = self.gn_fused(delta)
        return self.post(delta)

    def _compute_delta(self, student_bev, historic_bev, student_levels, historic_levels):
        prepared = self._prepare_target_prior(
            student_bev, historic_bev, student_levels, historic_levels
        )
        return self._compute_delta_from_prepared(prepared)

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

        delta = self._compute_delta(student_bev, historic_bev, student_levels, historic_levels)
        if self.fixed_gate:
            gate = torch.ones(
                (student_bev.shape[0], 1, student_bev.shape[-2], student_bev.shape[-1]),
                device=student_bev.device, dtype=student_bev.dtype,
            )
        else:
            gate = self.residual_gate(torch.cat([student_bev, delta], dim=1))
        return student_bev + self.residual_scale * gate * delta

class GateFeatureReducer(nn.Module):
    """Independent, branch-specific normalization/compression for gate inputs."""

    def __init__(self, in_channels, out_channels, gn_groups_preferred=32):
        super().__init__()
        out_channels = int(out_channels)
        self.net = nn.Sequential(
            nn.Conv2d(int(in_channels), out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(_pick_num_groups(out_channels, gn_groups_preferred), out_channels),
            nn.SiLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ImplicitLocalGlobalSpatialGate(nn.Module):
    """E3 gate: local spatial logits plus a global per-sample logit."""

    def __init__(
        self,
        in_channels,
        hidden_channels=32,
        kernel_size=3,
        gn_groups_preferred=32,
        gate_channels=1,
        local_init_bias=-2.0,
    ):
        super().__init__()
        hidden_channels = int(hidden_channels)
        kernel_size = int(kernel_size)
        padding = kernel_size // 2
        self.local_pre = nn.Sequential(
            nn.Conv2d(int(in_channels), hidden_channels, kernel_size=kernel_size,
                      padding=padding, bias=False),
            nn.GroupNorm(_pick_num_groups(hidden_channels, gn_groups_preferred), hidden_channels),
            nn.SiLU(inplace=True),
        )
        self.local_out = nn.Conv2d(hidden_channels, int(gate_channels), kernel_size=1, bias=True)
        # A pooled B=1 feature should not use BatchNorm/GroupNorm.
        self.global_pre = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(int(in_channels), hidden_channels, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
        )
        self.global_out = nn.Conv2d(hidden_channels, int(gate_channels), kernel_size=1, bias=True)
        nn.init.zeros_(self.local_out.weight)
        nn.init.constant_(self.local_out.bias, float(local_init_bias))
        nn.init.zeros_(self.global_out.weight)
        nn.init.zeros_(self.global_out.bias)

    def forward(self, x):
        logits = self.local_out(self.local_pre(x)) + self.global_out(self.global_pre(x))
        return torch.sigmoid(logits)


class ImplicitBevMultiScaleResidualGateFusion(BevMultiScaleResidualGateFusion):
    """E3 implicit spatial residual gate, with E2's delta path left unchanged.

    The gate sees separately reduced target, prior, and delta features.
    These reducers are used only to predict the gate: the CenterHead receives
    the unnormalized projected target plus the original delta residual.
    """

    _INFERENCE_GATE_MODES = {'SPATIAL', 'MEAN', 'OFF'}

    def __init__(
        self,
        *args,
        feature_reduced_channels=16,
        inference_gate_mode='SPATIAL',
        debug_stats_interval=0,
        student_final_channels=None,
        historic_final_channels=None,
        **kwargs,
    ):
        kwargs.pop('fixed_gate', None)
        gate_channels = int(kwargs.get('gate_channels', 1))
        out_channels = int(kwargs.get('out_channels'))
        if gate_channels not in (1, out_channels):
            raise ValueError(
                f'gate_channels must be 1 or out_channels ({out_channels}), got {gate_channels}'
            )

        # Build the unchanged E2 delta/alignment stack and its residual scale,
        # without allocating the legacy learned gate.
        super().__init__(
            *args,
            fixed_gate=True,
            student_final_channels=student_final_channels,
            historic_final_channels=historic_final_channels,
            **kwargs,
        )
        self.fixed_gate = False
        self.gate_type = 'IMPLICIT_LOCAL_GLOBAL'
        self.inference_gate_mode = self._validate_inference_gate_mode(inference_gate_mode)
        self.debug_stats_interval = max(0, int(debug_stats_interval))
        self._debug_stats_step = 0

        student_ch = self.out_channels if student_final_channels is None else int(student_final_channels)
        self.target_output_projection = (
            nn.Identity() if student_ch == self.out_channels
            else nn.Conv2d(student_ch, self.out_channels, kernel_size=1, bias=True)
        )

        reduced = int(feature_reduced_channels)
        if reduced <= 0:
            raise ValueError('feature_reduced_channels must be positive')
        gn_groups = int(kwargs.get('gn_groups_preferred', 32))
        target_source_channels = self.level_channels * (
            len(self.student_level_channels) + int(self.include_final_bev)
        )
        prior_source_channels = self.level_channels * (
            len(self.historic_level_channels) + int(self.include_final_bev)
        )
        self.target_reduce = GateFeatureReducer(target_source_channels, reduced, gn_groups)
        self.prior_reduce = GateFeatureReducer(prior_source_channels, reduced, gn_groups)
        self.delta_reduce = GateFeatureReducer(self.out_channels, reduced, gn_groups)
        self.residual_gate = ImplicitLocalGlobalSpatialGate(
            reduced * 3,
            hidden_channels=int(kwargs.get('residual_gate_hidden_channels', 32)),
            kernel_size=int(kwargs.get('residual_gate_kernel_size', 3)),
            gn_groups_preferred=gn_groups,
            gate_channels=gate_channels,
            local_init_bias=float(kwargs.get('gate_init_bias', -2.0)),
        )
        self.latest_debug_stats = {}

    @classmethod
    def _validate_inference_gate_mode(cls, mode):
        mode = str(mode).upper()
        if mode not in cls._INFERENCE_GATE_MODES:
            raise ValueError(
                f'Unsupported inference gate mode: {mode}. '
                f'Expected one of {sorted(cls._INFERENCE_GATE_MODES)}'
            )
        return mode

    def set_inference_gate_mode(self, mode):
        """Set the eval-only ablation mode: spatial, mean, or off."""
        self.inference_gate_mode = self._validate_inference_gate_mode(mode)

    @staticmethod
    def _mean_abs(x):
        return float(x.detach().float().abs().mean().item())

    def _should_collect_detailed_stats(self):
        if not self.training:
            return True
        self._debug_stats_step += 1
        return self.debug_stats_interval > 0 and self._debug_stats_step % self.debug_stats_interval == 0

    def _record_debug_stats(
        self,
        target,
        *,
        target_source=None,
        prior_source=None,
        gate_target=None,
        gate_prior=None,
        delta=None,
        gate=None,
        residual=None,
    ):
        # Keep train-time logging cheap; detailed diagnostics are sparse.
        with torch.no_grad():
            detailed = self._should_collect_detailed_stats()
            stats = {'gate_mode': 'spatial' if self.training else self.inference_gate_mode.lower()}

            target_abs = self._mean_abs(target) if residual is not None else None
            if gate is not None:
                flat = gate.detach().float().flatten()
                gate_mean = float(flat.mean().item())
                stats['gate_mean'] = gate_mean
                stats['gate_std'] = float(flat.std(unbiased=False).item())
                stats['effective_scale'] = float(self.residual_scale.detach().float().item() * gate_mean)
            if residual is not None:
                residual_abs = self._mean_abs(residual)
                stats['injection_ratio'] = residual_abs / max(target_abs, 1e-12)

            if detailed:
                stats['target_mean_abs'] = target_abs if target_abs is not None else self._mean_abs(target)
                if target_source is not None:
                    stats['delta_path_target_mean_abs'] = self._mean_abs(target_source)
                if prior_source is not None:
                    stats['delta_path_prior_mean_abs'] = self._mean_abs(prior_source)
                if delta is not None:
                    stats['delta_mean_abs'] = self._mean_abs(delta)
                if residual is not None:
                    stats['residual_mean_abs'] = residual_abs
                if gate is not None:
                    stats.update({
                        'gate_min': float(flat.min().item()),
                        'gate_max': float(flat.max().item()),
                        'gate_p10': float(torch.quantile(flat, 0.10).item()),
                        'gate_p50': float(torch.quantile(flat, 0.50).item()),
                        'gate_p90': float(torch.quantile(flat, 0.90).item()),
                    })
                if gate_target is not None and gate_prior is not None:
                    target_gate = gate_target.detach().float()
                    prior_gate = gate_prior.detach().float()
                    target_norm = torch.linalg.vector_norm(target_gate, dim=1)
                    prior_norm = torch.linalg.vector_norm(prior_gate, dim=1)
                    valid = (target_norm > 1e-6) & (prior_norm > 1e-6)
                    if bool(valid.any()):
                        cosine = (target_gate * prior_gate).sum(dim=1) / (
                            target_norm * prior_norm + 1e-6
                        )
                        stats['gate_target_prior_cosine'] = float(cosine[valid].mean().item())
            self.latest_debug_stats = stats

    def get_debug_stats(self):
        return dict(self.latest_debug_stats)

    def _compose_gate_inputs(self, target, delta, gate_target, gate_prior, gate_delta):
        """Compose E3's 48-channel implicit gate observation."""
        return torch.cat([gate_target, gate_prior, gate_delta], dim=1)

    def forward(
        self,
        student_bev,
        historic_bev=None,
        *,
        student_levels=None,
        historic_levels=None,
    ):
        target = self.target_output_projection(student_bev)
        if historic_bev is None:
            self._record_debug_stats(target)
            return target

        # OFF is eval-only and exactly returns projected target.
        gate_mode = 'SPATIAL' if self.training else self.inference_gate_mode
        if gate_mode == 'OFF':
            self._record_debug_stats(target)
            return target

        # Gate target/prior inputs are the exact resized/projection tensors used
        # below by the unchanged E2 delta fusion stack.
        prepared = self._prepare_target_prior(
            student_bev, historic_bev, student_levels, historic_levels
        )
        target_source = torch.cat(prepared['target_features'], dim=1)
        prior_source = torch.cat(prepared['prior_features'], dim=1)
        delta = self._compute_delta_from_prepared(prepared)
        assert delta.shape == target.shape, (
            f'delta shape {tuple(delta.shape)} must equal target shape {tuple(target.shape)}'
        )

        gate_target = self.target_reduce(target_source)
        gate_prior = self.prior_reduce(prior_source)
        gate_delta = self.delta_reduce(delta)
        gate_inputs = self._compose_gate_inputs(
            target, delta, gate_target, gate_prior, gate_delta
        )
        gate = self.residual_gate(gate_inputs)
        if gate_mode == 'MEAN':
            gate = gate.mean(dim=(2, 3), keepdim=True).expand_as(gate)

        residual = self.residual_scale * gate * delta
        fused = target + residual
        self._record_debug_stats(
            target,
            target_source=target_source,
            prior_source=prior_source,
            gate_target=gate_target,
            gate_prior=gate_prior,
            delta=delta,
            gate=gate,
            residual=residual,
        )
        return fused


class ExplicitResidualCompatibilityGateFusion(ImplicitBevMultiScaleResidualGateFusion):
    """E4: E3 plus three explicit target/residual compatibility channels.

    Qres is a deterministic, optionally detached gate observation. It never
    changes the 512-channel target main path, delta, or detection loss.
    """

    _INFERENCE_Q_MODES = {'NORMAL', 'BATCH_SHUFFLE', 'SPATIAL_SHUFFLE'}

    def __init__(
        self,
        *args,
        feature_reduced_channels=16,
        inference_q_mode='NORMAL',
        q_ratio_clip=3.0,
        q_l1_clip=3.0,
        q_eps=1e-6,
        q_detach=True,
        q_shuffle_seed=666,
        **kwargs,
    ):
        super().__init__(
            *args,
            feature_reduced_channels=feature_reduced_channels,
            **kwargs,
        )
        gate_channels = int(kwargs.get('gate_channels', 1))
        if gate_channels != 1:
            raise ValueError('E4 requires gate_channels=1 for a scalar BEV spatial gate')
        self.inference_q_mode = self._validate_inference_q_mode(inference_q_mode)
        self.q_ratio_clip = float(q_ratio_clip)
        self.q_l1_clip = float(q_l1_clip)
        self.q_eps = float(q_eps)
        self.q_detach = bool(q_detach)
        self.q_shuffle_seed = int(q_shuffle_seed)
        if self.q_ratio_clip <= 0 or self.q_l1_clip <= 0 or self.q_eps <= 0:
            raise ValueError('E4 Q ratio/l1 clips and epsilon must be positive')

        reduced = int(feature_reduced_channels)
        gn_groups = int(kwargs.get('gn_groups_preferred', 32))
        # Replace E3's 48-channel gate by the same gate with 48 + 3 inputs.
        # The old module is dereferenced, so no unused E3 gate parameters remain.
        self.residual_gate = ImplicitLocalGlobalSpatialGate(
            reduced * 3 + 3,
            hidden_channels=int(kwargs.get('residual_gate_hidden_channels', 32)),
            kernel_size=int(kwargs.get('residual_gate_kernel_size', 3)),
            gn_groups_preferred=gn_groups,
            gate_channels=1,
            local_init_bias=float(kwargs.get('gate_init_bias', -2.0)),
        )
        self.gate_type = 'EXPLICIT_RESIDUAL_COMPATIBILITY'
        self.latest_q_stats = {}

    @classmethod
    def _validate_inference_q_mode(cls, mode):
        mode = str(mode).upper()
        if mode not in cls._INFERENCE_Q_MODES:
            raise ValueError(
                f'Unsupported inference Q mode: {mode}. '
                f'Expected one of {sorted(cls._INFERENCE_Q_MODES)}'
            )
        return mode

    def set_inference_q_mode(self, mode):
        """Set the eval-only Q diagnostic mode."""
        self.inference_q_mode = self._validate_inference_q_mode(mode)

    def _compute_residual_compatibility(self, target, delta):
        assert target.shape == delta.shape, (
            f'E4 Q requires matching target/delta, got {tuple(target.shape)} and {tuple(delta.shape)}'
        )
        target_f = target.float()
        delta_f = delta.float()
        eps = self.q_eps

        target_l2 = torch.linalg.vector_norm(target_f, dim=1, keepdim=True)
        delta_l2 = torch.linalg.vector_norm(delta_f, dim=1, keepdim=True)
        valid = (target_l2 > eps) & (delta_l2 > eps)
        q_dir = (target_f * delta_f).sum(dim=1, keepdim=True) / (
            target_l2 * delta_l2 + eps
        )
        q_dir = torch.where(valid, q_dir, torch.zeros_like(q_dir))

        target_rms = target_f.square().mean(dim=1, keepdim=True).sqrt()
        delta_rms = delta_f.square().mean(dim=1, keepdim=True).sqrt()
        q_ratio = torch.log((delta_rms + eps) / (target_rms + eps))
        q_ratio = q_ratio.clamp(-self.q_ratio_clip, self.q_ratio_clip) / self.q_ratio_clip

        target_l1 = target_f.abs().mean(dim=1, keepdim=True)
        delta_l1 = delta_f.abs().mean(dim=1, keepdim=True)
        q_l1 = torch.log1p(delta_l1 / (target_l1 + eps))
        q_l1 = q_l1.clamp(0.0, self.q_l1_clip) / self.q_l1_clip

        q_res = torch.cat([q_dir, q_ratio, q_l1], dim=1).to(dtype=delta.dtype)
        return q_res.detach() if self.q_detach else q_res

    def _apply_q_mode(self, q_res):
        mode = 'NORMAL' if self.training else self.inference_q_mode
        if mode == 'NORMAL':
            return q_res, mode
        if mode == 'BATCH_SHUFFLE':
            if q_res.shape[0] < 2:
                raise RuntimeError(
                    'BATCH_SHUFFLE Q requires batch_size >= 2; use NORMAL for batch_size=1.'
                )
            perm = torch.roll(torch.arange(q_res.shape[0], device=q_res.device), shifts=1)
            return q_res.index_select(0, perm), mode

        # One deterministic spatial permutation is shared by all samples and
        # all three Q channels, preserving Q-channel relationships and marginals.
        num_cells = int(q_res.shape[-2] * q_res.shape[-1])
        generator = torch.Generator(device=q_res.device)
        generator.manual_seed(self.q_shuffle_seed)
        perm = torch.randperm(num_cells, generator=generator, device=q_res.device)
        shuffled = q_res.flatten(2).index_select(2, perm).view_as(q_res)
        return shuffled, mode

    def _compose_gate_inputs(self, target, delta, gate_target, gate_prior, gate_delta):
        q_res = self._compute_residual_compatibility(target, delta)
        q_res, q_mode = self._apply_q_mode(q_res)
        self.latest_q_stats = {'q_mode': q_mode.lower()}
        if not self.training:
            q_float = q_res.detach().float()
            self.latest_q_stats.update({
                'q_dir_mean': float(q_float[:, 0].mean().item()),
                'q_ratio_mean': float(q_float[:, 1].mean().item()),
                'q_l1_mean': float(q_float[:, 2].mean().item()),
            })
        return torch.cat([gate_target, gate_prior, gate_delta, q_res], dim=1)

    def get_debug_stats(self):
        stats = super().get_debug_stats()
        stats.update(self.latest_q_stats)
        return stats

    def forward(self, *args, **kwargs):
        self.latest_q_stats = {}
        return super().forward(*args, **kwargs)

