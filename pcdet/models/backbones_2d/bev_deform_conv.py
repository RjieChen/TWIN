"""
BEV backbone 可选的可变形卷积构建块（与 OpenPCDet 解耦，供 BaseBEVBackbone 按需引用）。

- deform_conv：torchvision.ops.DeformConv2d + 显式 offset 分支（DCNv1 风格）。
- modulated_deform_conv：torchvision.ops.deform_conv2d + offset/mask 分支（DCNv2），含零初始化、
  offset clamp 与 sigmoid(mask)，不依赖 mmcv。
"""
import logging
import math

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

try:
    from torchvision.ops import DeformConv2d as TVDeformConv2d
    from torchvision.ops import deform_conv2d as tv_deform_conv2d
except ImportError:  # 极端环境无 torchvision
    TVDeformConv2d = None
    tv_deform_conv2d = None


def _bn_relu(channels):
    return nn.Sequential(
        nn.BatchNorm2d(channels, eps=1e-3, momentum=0.01),
        nn.ReLU(),
    )


class DeformConv2d3x3Block(nn.Module):
    """3x3 可变形卷积 + BN + ReLU（torchvision，offset 由并行 3x3 conv 预测）。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=False):
        super().__init__()
        if TVDeformConv2d is None:
            raise ImportError('torchvision is required for DeformConv2d3x3Block')
        ks = kernel_size
        offset_channels = 2 * ks * ks
        self.offset_mask = nn.Conv2d(
            in_channels, offset_channels, kernel_size=ks, stride=1, padding=padding, bias=True
        )
        self.deform_conv = TVDeformConv2d(
            in_channels, out_channels, kernel_size=ks, stride=1, padding=padding, bias=bias
        )
        self.post = _bn_relu(out_channels)
        self._init_offset_branch()

    def _init_offset_branch(self):
        nn.init.constant_(self.offset_mask.weight, 0.0)
        if self.offset_mask.bias is not None:
            nn.init.constant_(self.offset_mask.bias, 0.0)

    def forward(self, x):
        offset = self.offset_mask(x)
        # 【增加这一行】：即使退化到 DCNv1，也绝对不许它乱飞！
        offset = torch.clamp(offset, min=-3.0, max=3.0) 
        x = self.deform_conv(x, offset)
        return self.post(x)


class SafeModulatedDeformConv2d(nn.Module):
    """DCNv2：torchvision.ops.deform_conv2d；offset 分支零初始化、offset clamp、mask sigmoid。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False):
        super().__init__()
        if tv_deform_conv2d is None:
            raise ImportError(
                'ModulatedDeformConv2d3x3Block requires mmcv with CUDA ops built for your PyTorch/CUDA. '
                'Install a matching mmcv, or set DCN_TYPE to deform_conv in config.'
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)

        ks = self.kernel_size[0]
        self._ks = ks

        self.weight = nn.Parameter(torch.Tensor(out_channels, in_channels, ks, ks))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)

        # 每个采样点 2 个 offset + 1 个 mask
        self.offset_conv = nn.Conv2d(
            in_channels,
            3 * ks * ks,
            kernel_size=ks,
            stride=1,
            padding=padding,
            bias=True,
        )
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)
        nn.init.constant_(self.offset_conv.weight, 0.0)
        nn.init.constant_(self.offset_conv.bias, 0.0)

    def forward(self, x):
        ks = self._ks
        out = self.offset_conv(x)
        oc = 2 * ks * ks
        offset = out[:, :oc, :, :]
        mask = out[:, oc:, :, :]
        offset = torch.clamp(offset, min=-3.0, max=3.0)
        mask = torch.sigmoid(mask)
        return tv_deform_conv2d(
            input=x,
            offset=offset,
            weight=self.weight,
            bias=self.bias,
            stride=self.stride,
            padding=self.padding,
            mask=mask,
        )


class SafeModulatedDeformConv2d3x3Block(nn.Module):
    """Safe DCNv2 + BN + ReLU。"""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=False):
        super().__init__()
        self.core = SafeModulatedDeformConv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=1, padding=padding, bias=bias
        )
        self.post = _bn_relu(out_channels)

    def forward(self, x):
        return self.post(self.core(x))


def build_inner_conv_block(in_channels, out_channels, dcn_type='standard'):
    """
    Args:
        dcn_type: 'standard' | 'deform_conv' | 'modulated_deform_conv'
    """
    if dcn_type == 'standard':
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.01),
            nn.ReLU(),
        )
    if dcn_type == 'deform_conv':
        return DeformConv2d3x3Block(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
    if dcn_type == 'modulated_deform_conv':
        return SafeModulatedDeformConv2d3x3Block(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
    raise ValueError(f'Unknown dcn_type: {dcn_type}')


def build_deform_conv(in_channels, out_channels, kernel_size, stride, padding, bias, dcn_type):
    """对外别名，语义与 build_inner_conv_block 一致（内层 stride 恒为 1）。"""
    pad = padding if padding is not None else kernel_size // 2
    if dcn_type == 'modulated_deform_conv':
        return SafeModulatedDeformConv2d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=pad, bias=bias
        )
    if dcn_type == 'deform_conv':
        if TVDeformConv2d is None:
            raise ImportError('torchvision is required for deform_conv')
        return TVDeformConv2d(in_channels, out_channels, kernel_size, stride=stride, padding=pad, bias=bias)
    raise NotImplementedError(f'build_deform_conv: unsupported dcn_type={dcn_type}')


def resolve_inner_layer_dcn_type(level_idx, inner_k, layer_num, model_cfg):
    """
    决定某一 BEV pyramid level 的第 inner_k 个内层 3x3 使用何种卷积。
    在 USE_DCN 且 level 属于 DCN_ON_LEVELS 时，仅最后 DCN_LAST_N_INNER_LAYERS 层使用 DCN，其余为 standard。
    """
    if not model_cfg.get('USE_DCN', False):
        return 'standard'
    levels = model_cfg.get('DCN_ON_LEVELS', None)
    if levels is None:
        logger.warning('USE_DCN is True but DCN_ON_LEVELS is not set; using standard conv everywhere.')
        return 'standard'
    if level_idx not in levels:
        return 'standard'
    dcn_type = model_cfg.get('DCN_TYPE', 'deform_conv')
    dcn_last_n = int(model_cfg.get('DCN_LAST_N_INNER_LAYERS', 2))
    if inner_k < max(0, layer_num - dcn_last_n):
        return 'standard'
    return dcn_type


def resolve_dcn_type_for_level(level_idx, model_cfg):
    """
    仅按 level 判断是否启用 DCN（不区分内层序号）。保留供旧逻辑或外部调用；
    BaseBEVBackbone 应使用 resolve_inner_layer_dcn_type。
    """
    if not model_cfg.get('USE_DCN', False):
        return 'standard'
    dcn_type = model_cfg.get('DCN_TYPE', 'deform_conv')
    levels = model_cfg.get('DCN_ON_LEVELS', None)
    if levels is None:
        logger.warning('USE_DCN is True but DCN_ON_LEVELS is not set; using standard conv everywhere.')
        return 'standard'
    if level_idx in levels:
        return dcn_type
    return 'standard'
