"""ONCE-style historic CNN branch utilities."""

import numpy as np
import torch.nn as nn

from pcdet.models import backbones_2d, backbones_3d
from pcdet.models.backbones_2d import map_to_bev
from pcdet.models.backbones_3d import vfe
from pcdet.models.detectors.hmds_net import (
    _init_teacher_bev_expand_duplicate,
    _init_teacher_bev_linear_project,
)


def build_once_branch(detector, teacher_cfg, dual_cfg, dataset, prefix='DualDetector'):
    teacher_voxel_size = list(dual_cfg.get('TEACHER_VOXEL_SIZE', [0.1, 0.1, 0.2]))
    if dual_cfg.get('TEACHER_POINT_CLOUD_RANGE', None) is not None:
        teacher_pc_range = np.array(dual_cfg.get('TEACHER_POINT_CLOUD_RANGE'), dtype=np.float32)
    else:
        teacher_pc_range = np.array(dataset.point_cloud_range, dtype=np.float32)
    grid_size = np.round(
        (teacher_pc_range[3:6] - teacher_pc_range[0:3]) / np.array(teacher_voxel_size)
    ).astype(np.int64)
    num_raw_features = dataset.point_feature_encoder.num_point_features

    detector.teacher_voxel_size = teacher_voxel_size
    detector.teacher_grid_size = grid_size
    detector.teacher_point_cloud_range = teacher_pc_range
    print(
        f'[{prefix}][HistoricGrid] VOXEL_SIZE={teacher_voxel_size}, '
        f'grid(X,Y,Z)={tuple(int(x) for x in grid_size)}, pc_range={teacher_pc_range.tolist()}'
    )

    detector.teacher_vfe = vfe.__all__[teacher_cfg.VFE.NAME](
        model_cfg=teacher_cfg.VFE,
        num_point_features=num_raw_features,
        point_cloud_range=teacher_pc_range,
        voxel_size=teacher_voxel_size,
        grid_size=grid_size,
        depth_downsample_factor=None,
    )
    detector.teacher_backbone_3d = backbones_3d.__all__[teacher_cfg.BACKBONE_3D.NAME](
        model_cfg=teacher_cfg.BACKBONE_3D,
        input_channels=detector.teacher_vfe.get_output_feature_dim(),
        grid_size=grid_size,
        voxel_size=teacher_voxel_size,
        point_cloud_range=teacher_pc_range,
    )
    detector.teacher_map_to_bev = map_to_bev.__all__[teacher_cfg.MAP_TO_BEV.NAME](
        model_cfg=teacher_cfg.MAP_TO_BEV,
        grid_size=grid_size,
    )
    detector.teacher_backbone_2d = backbones_2d.__all__[teacher_cfg.BACKBONE_2D.NAME](
        model_cfg=teacher_cfg.BACKBONE_2D,
        input_channels=detector.teacher_map_to_bev.num_bev_features,
    )
    detector.teacher_bev_channels = detector.teacher_backbone_2d.num_bev_features

    declared = int(detector.teacher_map_to_bev.num_bev_features)
    actual_in_cfg = dual_cfg.get('TEACHER_BEV_IN_CHANNELS', None)
    detector.teacher_bev_expand = None
    if actual_in_cfg is not None:
        actual_in = int(actual_in_cfg)
        if actual_in == declared:
            pass
        elif 2 * actual_in == declared:
            detector.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
            _init_teacher_bev_expand_duplicate(actual_in, declared, detector.teacher_bev_expand)
            print(f'[{prefix}] historic BEV duplicate 1x1: {actual_in} -> {declared} (trainable)')
        else:
            detector.teacher_bev_expand = nn.Conv2d(actual_in, declared, kernel_size=1, bias=False)
            _init_teacher_bev_linear_project(detector.teacher_bev_expand)
            print(f'[{prefix}] historic BEV linear 1x1: {actual_in} -> {declared} (trainable)')


def forward_once_bev(detector, batch_dict):
    teacher_dict = {
        'batch_size': batch_dict['batch_size'],
        'voxels': batch_dict['teacher_voxels'],
        'voxel_coords': batch_dict['teacher_voxel_coords'],
        'voxel_num_points': batch_dict['teacher_voxel_num_points'],
        'use_lead_xyz': batch_dict.get('use_lead_xyz', True),
    }
    teacher_dict = detector.teacher_vfe(teacher_dict)
    teacher_dict = detector.teacher_backbone_3d(teacher_dict)
    teacher_dict = detector.teacher_map_to_bev(teacher_dict)
    sf = teacher_dict['spatial_features']
    if detector.teacher_bev_expand is not None:
        if sf.shape[1] != detector.teacher_bev_expand.in_channels:
            raise RuntimeError(
                f'HeightCompression {sf.shape[1]} ch vs expand expects {detector.teacher_bev_expand.in_channels}'
            )
        teacher_dict['spatial_features'] = detector.teacher_bev_expand(sf)
    elif sf.shape[1] != detector.teacher_map_to_bev.num_bev_features:
        raise RuntimeError(
            f'HeightCompression {sf.shape[1]} != {detector.teacher_map_to_bev.num_bev_features}; '
            f'set DUAL.TEACHER_BEV_IN_CHANNELS if needed.'
        )
    teacher_dict = detector.teacher_backbone_2d(teacher_dict)
    return teacher_dict
