"""BEV feature knowledge-distillation losses for OpenPCDet.

The loss receives student / teacher BEV embeddings that have already been
projected to a shared channel dimension and aligned spatially.  Implementations
include simple MSE / Smooth-L1 plus a foreground-mask weighted MSE that uses
the GT boxes to upweight object regions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MSEFeatureLoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, student_feat, teacher_feat, **_):
        return F.mse_loss(student_feat, teacher_feat, reduction=self.reduction)


class SmoothL1FeatureLoss(nn.Module):
    def __init__(self, beta=1.0, reduction='mean'):
        super().__init__()
        self.beta = beta
        self.reduction = reduction

    def forward(self, student_feat, teacher_feat, **_):
        return F.smooth_l1_loss(
            student_feat, teacher_feat,
            beta=self.beta, reduction=self.reduction,
        )


class CosineFeatureLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, student_feat, teacher_feat, **_):
        s = F.normalize(student_feat, dim=1)
        t = F.normalize(teacher_feat, dim=1)
        return (1.0 - (s * t).sum(dim=1)).mean()


class FGMaskMSEFeatureLoss(nn.Module):
    """MSE feature loss whose foreground pixels are upweighted using GT boxes
    rasterised onto the BEV grid.  Falls back to plain MSE when no GT is given.
    """
    def __init__(self, fg_weight=2.0, bg_weight=1.0, gt_extra_width=0.0):
        super().__init__()
        self.fg_weight = float(fg_weight)
        self.bg_weight = float(bg_weight)
        self.gt_extra_width = float(gt_extra_width)

    @staticmethod
    def _rasterise_fg_mask(gt_boxes, feat_shape, point_cloud_range, gt_extra_width=0.0):
        """
        Args:
            gt_boxes: (B, N, >=7) [x,y,z,dx,dy,dz,heading,...]; padded with zeros.
            feat_shape: (B, C, H, W) feature shape.
            point_cloud_range: array of length 6 in lidar coords.
        Returns:
            mask: (B, 1, H, W) {0, 1}-valued tensor on the same device.
        """
        B, _, H, W = feat_shape
        device = gt_boxes.device
        x_min, y_min = point_cloud_range[0], point_cloud_range[1]
        x_max, y_max = point_cloud_range[3], point_cloud_range[4]
        sx = (x_max - x_min) / W
        sy = (y_max - y_min) / H

        xs = torch.arange(W, device=device, dtype=gt_boxes.dtype) * sx + x_min + 0.5 * sx
        ys = torch.arange(H, device=device, dtype=gt_boxes.dtype) * sy + y_min + 0.5 * sy
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')  # (H, W)

        mask = torch.zeros((B, 1, H, W), dtype=gt_boxes.dtype, device=device)
        for b in range(B):
            boxes = gt_boxes[b]
            valid = boxes[:, 3] > 0
            boxes = boxes[valid]
            if boxes.numel() == 0:
                continue
            cx = boxes[:, 0:1]
            cy = boxes[:, 1:2]
            dx = boxes[:, 3:4] + gt_extra_width
            dy = boxes[:, 4:5] + gt_extra_width
            yaw = boxes[:, 6:7]

            cos_t = torch.cos(yaw)
            sin_t = torch.sin(yaw)

            # (N, H, W) local box-frame coords
            xr = grid_x.unsqueeze(0) - cx.unsqueeze(-1)
            yr = grid_y.unsqueeze(0) - cy.unsqueeze(-1)
            xb = xr * cos_t.unsqueeze(-1) + yr * sin_t.unsqueeze(-1)
            yb = -xr * sin_t.unsqueeze(-1) + yr * cos_t.unsqueeze(-1)

            inside = (xb.abs() <= dx.unsqueeze(-1) * 0.5) & (yb.abs() <= dy.unsqueeze(-1) * 0.5)
            inside = inside.any(dim=0).to(gt_boxes.dtype)
            mask[b, 0] = inside
        return mask

    def forward(self, student_feat, teacher_feat, gt_boxes=None, point_cloud_range=None, **_):
        diff = (student_feat - teacher_feat).pow(2)
        if gt_boxes is None or point_cloud_range is None:
            return diff.mean()

        with torch.no_grad():
            fg_mask = self._rasterise_fg_mask(
                gt_boxes=gt_boxes,
                feat_shape=student_feat.shape,
                point_cloud_range=point_cloud_range,
                gt_extra_width=self.gt_extra_width,
            )
        weight = fg_mask * self.fg_weight + (1.0 - fg_mask) * self.bg_weight
        weighted = diff.mean(dim=1, keepdim=True) * weight
        return weighted.mean()


_LOSS_REGISTRY = {
    'mse': MSEFeatureLoss,
    'smooth_l1': SmoothL1FeatureLoss,
    'cosine': CosineFeatureLoss,
    'fg_mse': FGMaskMSEFeatureLoss,
}


def build_kd_loss(cfg):
    """Construct a KD loss module from a config dict-like.

    cfg supports the shape::

        cfg = {
            'TYPE': 'mse' | 'smooth_l1' | 'cosine' | 'fg_mse',
            <type-specific kwargs>
        }
    """
    if cfg is None:
        return MSEFeatureLoss()
    name = (cfg.get('TYPE', 'mse') if hasattr(cfg, 'get') else 'mse').lower()
    if name not in _LOSS_REGISTRY:
        raise NotImplementedError(f'Unknown KD loss type: {name}')
    kwargs = {}
    if name == 'smooth_l1':
        kwargs['beta'] = float(cfg.get('BETA', 1.0))
    elif name == 'fg_mse':
        kwargs['fg_weight'] = float(cfg.get('FG_WEIGHT', 2.0))
        kwargs['bg_weight'] = float(cfg.get('BG_WEIGHT', 1.0))
        kwargs['gt_extra_width'] = float(cfg.get('GT_EXTRA_WIDTH', 0.0))
    return _LOSS_REGISTRY[name](**kwargs)
