import torch
import torch.nn as nn
import torch.nn.functional as F


def _window_partition(x, window_size):
    b, h, w, c = x.shape
    x = x.view(b, h // window_size, window_size, w // window_size, window_size, c)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return windows.view(-1, window_size * window_size, c)


def _window_reverse(windows, window_size, batch_size, height, width):
    x = windows.view(batch_size, height // window_size, width // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    return x.view(batch_size, height, width, -1)


class _WindowAttentionLayer(nn.Module):
    def __init__(self, channels, num_heads, window_size, mlp_ratio=2.0, dropout=0.0, attn_dropout=0.0,
                 use_shift=False):
        super().__init__()
        self.window_size = int(window_size)
        self.shift_size = self.window_size // 2 if bool(use_shift) else 0
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=int(num_heads),
            dropout=float(attn_dropout),
            batch_first=True,
        )
        self.drop = nn.Dropout(float(dropout))
        hidden_channels = int(channels * float(mlp_ratio))
        self.norm2 = nn.LayerNorm(channels)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden_channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(hidden_channels, channels),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        shortcut = x
        x = x.permute(0, 2, 3, 1).contiguous()

        pad_h = (self.window_size - h % self.window_size) % self.window_size
        pad_w = (self.window_size - w % self.window_size) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        hp, wp = x.shape[1], x.shape[2]

        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        windows = _window_partition(x, self.window_size)
        attn_in = self.norm1(windows)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, need_weights=False)
        windows = windows + self.drop(attn_out)
        windows = windows + self.mlp(self.norm2(windows))

        x = _window_reverse(windows, self.window_size, b, hp, wp)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        if pad_h or pad_w:
            x = x[:, :h, :w, :].contiguous()
        x = x.permute(0, 3, 1, 2).contiguous()
        return x


class BEVWindowAttention(nn.Module):
    def __init__(self, model_cfg, input_channels):
        super().__init__()
        self.model_cfg = model_cfg
        self.in_channels = int(model_cfg.get('IN_CHANNELS', input_channels))
        self.attn_channels = int(model_cfg.get('ATTN_CHANNELS', 128))
        self.depth = int(model_cfg.get('DEPTH', 1))
        self.window_size = int(model_cfg.get('WINDOW_SIZE', 8))
        self.num_heads = int(model_cfg.get('NUM_HEADS', 4))
        self.use_shift = bool(model_cfg.get('USE_SHIFT', False))
        self.out_key = model_cfg.get('OUT_KEY', 'spatial_features_2d')
        self.fusion_mode = str(model_cfg.get('FUSION_MODE', 'ADD')).upper()
        self.modulation_scale = float(model_cfg.get('MODULATION_SCALE', 0.05))
        self.gamma_scale = float(model_cfg.get('GAMMA_SCALE', self.modulation_scale))
        self.beta_scale = float(model_cfg.get('BETA_SCALE', self.modulation_scale))
        self.beta_mode = str(model_cfg.get('BETA_MODE', 'RELATIVE')).upper()

        self.reduce = nn.Conv2d(self.in_channels, self.attn_channels, kernel_size=1, bias=False)
        self.layers = nn.ModuleList([
            _WindowAttentionLayer(
                channels=self.attn_channels,
                num_heads=self.num_heads,
                window_size=self.window_size,
                mlp_ratio=float(model_cfg.get('MLP_RATIO', 2.0)),
                dropout=float(model_cfg.get('DROPOUT', 0.0)),
                attn_dropout=float(model_cfg.get('ATTN_DROPOUT', 0.0)),
                use_shift=self.use_shift and i % 2 == 1,
            )
            for i in range(self.depth)
        ])
        self.restore = nn.Conv2d(self.attn_channels, self.in_channels, kernel_size=1, bias=True)

        beta_init = float(model_cfg.get('BETA_INIT', 0.01))
        if self.fusion_mode == 'ADD':
            self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))
        else:
            self.register_buffer('beta', torch.tensor(beta_init, dtype=torch.float32), persistent=False)
        if self.fusion_mode == 'FILM':
            gn_groups = self._get_gn_groups(int(model_cfg.get('GN_GROUPS', 32)), self.in_channels)
            self.film_head = nn.Sequential(
                nn.Conv2d(self.in_channels, self.in_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn_groups, self.in_channels),
                nn.SiLU(inplace=True),
                nn.Conv2d(self.in_channels, self.in_channels * 2, kernel_size=1, bias=True),
            )
            if bool(model_cfg.get('GAMMA_BETA_ZERO_INIT', True)):
                nn.init.zeros_(self.film_head[-1].weight)
                nn.init.zeros_(self.film_head[-1].bias)
        elif self.fusion_mode == 'ADD':
            nn.init.zeros_(self.restore.weight)
            nn.init.zeros_(self.restore.bias)
            self.film_head = None
        else:
            raise ValueError(f'Unsupported BEV_CONTEXT.FUSION_MODE: {self.fusion_mode}')
        self.latest_stats = {}

    @staticmethod
    def _get_gn_groups(requested_groups, channels):
        groups = min(int(requested_groups), int(channels))
        while channels % groups != 0:
            groups -= 1
        return groups

    def forward(self, batch_dict):
        x = batch_dict['spatial_features_2d']
        if x.shape[1] != self.in_channels:
            raise ValueError(f'BEVWindowAttention expected {self.in_channels} channels, got {x.shape[1]}')
        context = self.reduce(x)
        for layer in self.layers:
            context = layer(context)
        context = self.restore(context)
        gamma = beta = gamma_mod = beta_mod = modulation_mult = update = None
        if self.fusion_mode == 'FILM':
            gamma, beta = self.film_head(context).chunk(2, dim=1)
            gamma_mod = torch.tanh(gamma)
            beta_mod = torch.tanh(beta)
            modulation_mult = 1.0 + self.gamma_scale * gamma_mod
            if self.beta_mode == 'RELATIVE':
                beta_ref = x.detach().abs().mean(dim=(2, 3), keepdim=True)
                update = self.beta_scale * beta_mod * beta_ref
            elif self.beta_mode == 'ABSOLUTE':
                update = self.beta_scale * beta_mod
            elif self.beta_mode == 'NONE':
                update = beta_mod.new_zeros(beta_mod.shape)
            else:
                raise ValueError(f'Unsupported BEV_CONTEXT.BETA_MODE: {self.beta_mode}')
            out = x * modulation_mult
            out.add_(update)
        else:
            update = self.beta * context
            out = x + update
        batch_dict[self.out_key] = out

        if bool(self.model_cfg.get('LOG_STATS', True)):
            with torch.no_grad():
                eps = 1e-6
                x_det = x.detach().float()
                context_det = context.detach().float()
                update_det = update.detach().float()
                out_det = out.detach().float()
                x_abs = x_det.abs().mean()
                context_abs = context_det.abs().mean()
                update_abs = update_det.abs().mean()
                out_abs = out_det.abs().mean()
                out_delta_det = out_det - x_det
                out_delta_abs = out_delta_det.abs().mean()
                self.latest_stats = {
                    'bev_ctx_is_film': float(self.fusion_mode == 'FILM'),
                    'bev_ctx_x_abs_mean': float(x_abs.cpu()),
                    'bev_ctx_context_abs_mean': float(context_abs.cpu()),
                    'bev_ctx_update_abs_mean': float(update_abs.cpu()),
                    'bev_ctx_out_abs_mean': float(out_abs.cpu()),
                    'bev_ctx_context_to_x': float((context_abs / (x_abs + eps)).cpu()),
                    'bev_ctx_update_to_x': float((update_abs / (x_abs + eps)).cpu()),
                    'bev_ctx_out_to_x': float((out_abs / (x_abs + eps)).cpu()),
                    'bev_ctx_out_delta_abs_mean': float(out_delta_abs.cpu()),
                    'bev_ctx_out_delta_to_x': float((out_delta_abs / (x_abs + eps)).cpu()),
                    'bev_ctx_context_rms': float(context_det.pow(2).mean().sqrt().cpu()),
                    'bev_ctx_update_rms': float(update_det.pow(2).mean().sqrt().cpu()),
                    'bev_ctx_out_delta_rms': float(out_delta_det.pow(2).mean().sqrt().cpu()),
                    'bev_ctx_context_abs_max': float(context_det.abs().amax().cpu()),
                    'bev_ctx_update_abs_max': float(update_det.abs().amax().cpu()),
                    'bev_ctx_out_delta_abs_max': float(out_delta_det.abs().amax().cpu()),
                }
                if self.fusion_mode == 'FILM':
                    gamma_det = gamma.detach().float()
                    beta_det = beta.detach().float()
                    gamma_mod_det = gamma_mod.detach().float()
                    beta_mod_det = beta_mod.detach().float()
                    modulation_mult_det = modulation_mult.detach().float()
                    mul_update_det = x_det * (modulation_mult_det - 1.0)
                    mul_update_abs = mul_update_det.abs().mean()
                    add_update_abs = update_abs
                    gamma_sat = (gamma_mod_det.abs() > 0.95).float().mean()
                    beta_sat = (beta_mod_det.abs() > 0.95).float().mean()
                    self.latest_stats.update({
                        'bev_ctx_modulation_scale': self.modulation_scale,
                        'bev_ctx_gamma_scale': self.gamma_scale,
                        'bev_ctx_beta_scale': self.beta_scale,
                        'bev_ctx_beta_is_relative': float(self.beta_mode == 'RELATIVE'),
                        'bev_ctx_beta_is_absolute': float(self.beta_mode == 'ABSOLUTE'),
                        'bev_ctx_gamma_abs_mean': float(gamma_det.abs().mean().cpu()),
                        'bev_ctx_gamma_abs_max': float(gamma_det.abs().amax().cpu()),
                        'bev_ctx_gamma_rms': float(gamma_det.pow(2).mean().sqrt().cpu()),
                        'bev_ctx_gamma_tanh_abs_mean': float(gamma_mod_det.abs().mean().cpu()),
                        'bev_ctx_gamma_tanh_sat_frac': float(gamma_sat.cpu()),
                        'bev_ctx_beta_abs_mean': float(beta_det.abs().mean().cpu()),
                        'bev_ctx_beta_abs_max': float(beta_det.abs().amax().cpu()),
                        'bev_ctx_beta_rms': float(beta_det.pow(2).mean().sqrt().cpu()),
                        'bev_ctx_beta_tanh_abs_mean': float(beta_mod_det.abs().mean().cpu()),
                        'bev_ctx_beta_tanh_sat_frac': float(beta_sat.cpu()),
                        'bev_ctx_modulation_mult_min': float(modulation_mult_det.min().cpu()),
                        'bev_ctx_modulation_mult_max': float(modulation_mult_det.max().cpu()),
                        'bev_ctx_modulation_mult_mean': float(modulation_mult_det.mean().cpu()),
                        'bev_ctx_modulation_mult_abs_delta_mean': float((modulation_mult_det - 1.0).abs().mean().cpu()),
                        'bev_ctx_mul_update_abs_mean': float(mul_update_abs.cpu()),
                        'bev_ctx_mul_update_to_x': float((mul_update_abs / (x_abs + eps)).cpu()),
                        'bev_ctx_mul_update_rms': float(mul_update_det.pow(2).mean().sqrt().cpu()),
                        'bev_ctx_add_update_abs_mean': float(add_update_abs.cpu()),
                        'bev_ctx_add_update_to_x': float((add_update_abs / (x_abs + eps)).cpu()),
                    })
                else:
                    self.latest_stats['bev_ctx_beta'] = float(self.beta.detach().float().cpu())
        return batch_dict

    def get_stats(self):
        return dict(self.latest_stats)


__all__ = {
    'BEVWindowAttention': BEVWindowAttention,
}
