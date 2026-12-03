import torch.nn as nn


def make_conv_gn_relu(in_channels, out_channels, gn_groups=32):
    groups = min(int(gn_groups), int(out_channels))
    while out_channels % groups != 0 and groups > 1:
        groups -= 1
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True),
        nn.GroupNorm(groups, out_channels),
        nn.ReLU(inplace=True),
    )
