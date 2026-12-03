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
        nn.init.zeros_(self.restore.weight)
        nn.init.zeros_(self.restore.bias)

        beta_init = float(model_cfg.get('BETA_INIT', 0.01))
        self.beta = nn.Parameter(torch.tensor(beta_init, dtype=torch.float32))

    def forward(self, batch_dict):
        x = batch_dict['spatial_features_2d']
        if x.shape[1] != self.in_channels:
            raise ValueError(f'BEVWindowAttention expected {self.in_channels} channels, got {x.shape[1]}')
        context = self.reduce(x)
        for layer in self.layers:
            context = layer(context)
        context = self.restore(context)
        batch_dict[self.out_key] = x + self.beta * context
        return batch_dict


__all__ = {
    'BEVWindowAttention': BEVWindowAttention,
}
