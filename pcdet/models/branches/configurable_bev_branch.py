"""Config-driven BEV branch builder for CNN/Transformer fusion detectors."""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
import torch.nn as nn

from pcdet.models import backbones_2d, backbones_3d
from pcdet.models.backbones_2d import map_to_bev
from pcdet.models.backbones_3d import vfe
from pcdet.utils.spconv_utils import find_all_spconv_keys


BRANCH_MODULE_SUFFIXES = ('vfe', 'backbone_3d', 'map_to_bev', 'backbone_2d')


def _log_info(message):
    print(message)
    logger = logging.getLogger('pcdet.utils.common_utils')
    if logger.handlers:
        logger.info(message)


def _branch_attr(branch_name, suffix):
    return f'{branch_name}_{suffix}'


def _as_array(values, dtype=np.float32):
    return np.array(values, dtype=dtype)


class BevChannelAdapter(nn.Module):
    def __init__(self, in_channels, out_channels, init='duplicate'):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.proj = nn.Conv2d(self.in_channels, self.out_channels, kernel_size=1, bias=False)
        self._logged = False
        self._init_weights(str(init).lower())

    def _init_weights(self, init):
        with torch.no_grad():
            self.proj.weight.zero_()
            if init == 'duplicate' and self.out_channels == 2 * self.in_channels:
                for idx in range(self.in_channels):
                    self.proj.weight[idx, idx, 0, 0] = 1.0
                    self.proj.weight[idx + self.in_channels, idx, 0, 0] = 1.0
            else:
                nn.init.kaiming_uniform_(self.proj.weight, a=5.0 ** 0.5)

    def forward(self, batch_dict):
        spatial_features = batch_dict['spatial_features']
        if spatial_features.shape[1] == self.out_channels:
            return batch_dict
        if spatial_features.shape[1] != self.in_channels:
            raise RuntimeError(
                f'BEV_CHANNEL_ADAPTER expected {self.in_channels} input channels or already '
                f'{self.out_channels}, got {spatial_features.shape[1]}'
            )
        if not self._logged:
            _log_info(f'[BEV_CHANNEL_ADAPTER] applied: {self.in_channels} -> {self.out_channels}')
            self._logged = True
        batch_dict['spatial_features'] = self.proj(spatial_features)
        return batch_dict


def build_bev_branch(detector, branch_name, branch_cfg, dataset):
    """Build one complete VFE -> 3D backbone -> BEV map -> 2D backbone branch."""
    branch_name = str(branch_name).lower()
    point_cloud_range = _as_array(branch_cfg.get('POINT_CLOUD_RANGE', dataset.point_cloud_range))
    voxel_size = list(branch_cfg.get('VOXEL_SIZE', dataset.voxel_size))
    grid_size = np.round(
        (point_cloud_range[3:6] - point_cloud_range[0:3]) / np.array(voxel_size)
    ).astype(np.int64)

    num_raw_features = dataset.point_feature_encoder.num_point_features
    depth_downsample_factor = branch_cfg.get(
        'DEPTH_DOWNSAMPLE_FACTOR', getattr(dataset, 'depth_downsample_factor', None)
    )

    vfe_module = vfe.__all__[branch_cfg.VFE.NAME](
        model_cfg=branch_cfg.VFE,
        num_point_features=num_raw_features,
        point_cloud_range=point_cloud_range,
        voxel_size=voxel_size,
        grid_size=grid_size,
        depth_downsample_factor=depth_downsample_factor,
    )
    # PointPillar-style branches can scatter VFE output directly to BEV and do
    # not define a 3D backbone. Mirror Detector3DTemplate's optional module
    # semantics while leaving existing voxel-CNN/DSVT branches unchanged.
    backbone_3d_module = None
    if branch_cfg.get('BACKBONE_3D', None) is not None:
        backbone_3d_module = backbones_3d.__all__[branch_cfg.BACKBONE_3D.NAME](
            model_cfg=branch_cfg.BACKBONE_3D,
            input_channels=vfe_module.get_output_feature_dim(),
            grid_size=grid_size,
            voxel_size=voxel_size,
            point_cloud_range=point_cloud_range,
        )
    map_to_bev_module = map_to_bev.__all__[branch_cfg.MAP_TO_BEV.NAME](
        model_cfg=branch_cfg.MAP_TO_BEV,
        grid_size=grid_size,
    )
    bev_adapter = None
    if branch_cfg.get('BEV_CHANNEL_ADAPTER', None) is not None:
        adapter_cfg = branch_cfg.BEV_CHANNEL_ADAPTER
        bev_adapter = BevChannelAdapter(
            in_channels=adapter_cfg.IN_CHANNELS,
            out_channels=adapter_cfg.get('OUT_CHANNELS', map_to_bev_module.num_bev_features),
            init=adapter_cfg.get('INIT', 'duplicate'),
        )

    backbone_2d_module = backbones_2d.__all__[branch_cfg.BACKBONE_2D.NAME](
        model_cfg=branch_cfg.BACKBONE_2D,
        input_channels=map_to_bev_module.num_bev_features,
    )

    modules = {
        'vfe': vfe_module,
        'map_to_bev': map_to_bev_module,
        'backbone_2d': backbone_2d_module,
    }
    if backbone_3d_module is not None:
        modules['backbone_3d'] = backbone_3d_module
    if bev_adapter is not None:
        modules['bev_adapter'] = bev_adapter
    for suffix, module in modules.items():
        detector.add_module(_branch_attr(branch_name, suffix), module)

    return {
        'name': branch_name,
        'cfg': branch_cfg,
        'modules': modules,
        'point_cloud_range': point_cloud_range,
        'voxel_size': voxel_size,
        'grid_size': grid_size,
        'bev_channels': backbone_2d_module.num_bev_features,
        'level_channels': list(branch_cfg.BACKBONE_2D.get('NUM_UPSAMPLE_FILTERS', [])),
        'input_prefix': branch_cfg.get('INPUT_PREFIX', ''),
    }


def forward_bev_branch(branch, batch_dict):
    """Run one branch and return its BEV feature dictionary."""
    prefix = str(branch.get('input_prefix', '') or '')
    key_prefix = f'{prefix}_' if prefix else ''
    branch_dict = dict(batch_dict)
    if key_prefix:
        branch_dict['voxels'] = batch_dict[f'{key_prefix}voxels']
        branch_dict['voxel_coords'] = batch_dict[f'{key_prefix}voxel_coords']
        branch_dict['voxel_num_points'] = batch_dict[f'{key_prefix}voxel_num_points']
    for module_name in BRANCH_MODULE_SUFFIXES:
        module = branch['modules'].get(module_name, None)
        if module is None:
            continue
        branch_dict = module(branch_dict)
        if module_name == 'map_to_bev' and branch['modules'].get('bev_adapter', None) is not None:
            branch_dict = branch['modules']['bev_adapter'](branch_dict)
    return branch_dict


def adapt_spconv_weights(module, local_state, disk_state):
    spconv_keys = find_all_spconv_keys(module)
    new_state = {}
    for key, value in disk_state.items():
        if key not in local_state:
            continue
        target_shape = local_state[key].shape
        if value.shape == target_shape:
            new_state[key] = value
            continue
        if key in spconv_keys and value.dim() == 5:
            transposed = value.transpose(-1, -2).contiguous()
            if transposed.shape == target_shape:
                new_state[key] = transposed
                continue
            # Standard OpenPCDet spconv 1.x checkpoint layout:
            #   (k1, k2, k3, c_in, c_out)
            # Current spconv implicit-GEMM layout:
            #   (c_out, k1, k2, k3, c_in)
            old_to_implicit = value.permute(4, 0, 1, 2, 3).contiguous()
            if old_to_implicit.shape == target_shape:
                new_state[key] = old_to_implicit
                continue
            # Retain the reverse-layout compatibility path used by existing
            # checkpoints whose source tensor already starts with c_out.
            permuted = value.permute(1, 2, 3, 4, 0).contiguous()
            if permuted.shape == target_shape:
                new_state[key] = permuted
                continue
    return new_state


def _remap_checkpoint_state(disk_state):
    remapped = {name: {} for name in BRANCH_MODULE_SUFFIXES}
    for key, value in disk_state.items():
        key = str(key)
        for module_name in BRANCH_MODULE_SUFFIXES:
            source_prefix = 'map_to_bev.' if module_name == 'map_to_bev' else f'{module_name}.'
            if key.startswith(source_prefix):
                remapped[module_name][key[len(source_prefix):]] = value
                break
    return remapped


def load_pretrained_branch(detector, branch, ckpt_path, log_prefix):
    """Load a standard OpenPCDet checkpoint into a named branch."""
    if ckpt_path is None or not str(ckpt_path):
        _log_info(f'[{log_prefix}] PRETRAINED_CKPT not set; branch starts from random weights.')
        return
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'Branch checkpoint not found: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location='cpu')
    disk_state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    remapped = _remap_checkpoint_state(disk_state)
    recognized_prefixes = tuple(
        'map_to_bev.' if name == 'map_to_bev' else f'{name}.'
        for name in BRANCH_MODULE_SUFFIXES
    )
    ignored_non_branch = [
        str(key) for key in disk_state
        if not str(key).startswith(recognized_prefixes)
    ]

    _log_info('=' * 78)
    _log_info(f'[{log_prefix}] checkpoint: {ckpt_path}')
    _log_info(
        f'[{log_prefix}] ignored_non_branch={len(ignored_non_branch)} '
        '(dense heads/optimizer/other detector tensors are not migrated)'
    )
    if ignored_non_branch:
        _log_info(f'[{log_prefix}] ignored_non_branch examples: {ignored_non_branch[:8]}')
    load_stats = {}
    for module_name in BRANCH_MODULE_SUFFIXES:
        module = branch['modules'].get(module_name, None)
        if module is None:
            load_stats[module_name] = {
                'source': len(remapped[module_name]), 'applied': 0, 'local': 0,
                'missing': 0, 'unexpected': len(remapped[module_name]),
            }
            _log_info(
                f'[{log_prefix}] {module_name}: not configured in target branch; skipped'
            )
            continue
        source_state = remapped[module_name]
        if not source_state:
            local_count = len(module.state_dict())
            load_stats[module_name] = {
                'source': 0, 'applied': 0, 'local': local_count,
                'missing': local_count, 'unexpected': 0,
            }
            _log_info(
                f'[{log_prefix}] {module_name}: no source tensors, '
                f'missing={local_count}, unexpected_or_incompatible=0'
            )
            continue
        local_state = module.state_dict()
        adapted_state = adapt_spconv_weights(module, local_state, source_state)
        if module_name == 'vfe':
            input_adapt_cfg = branch['cfg'].get('PRETRAINED_VFE_INPUT_ADAPT', None)
            if input_adapt_cfg is not None:
                tensor_key = str(input_adapt_cfg.get(
                    'TENSOR_KEY', 'pfn_layers.0.linear.weight'
                ))
                keep_indices = [int(x) for x in input_adapt_cfg.SOURCE_KEEP_INDICES]
                if tensor_key not in source_state or tensor_key not in local_state:
                    raise KeyError(
                        f'PRETRAINED_VFE_INPUT_ADAPT tensor {tensor_key!r} is not '
                        'present in both source and target VFE states'
                    )
                source_tensor = source_state[tensor_key]
                target_tensor = local_state[tensor_key]
                if source_tensor.dim() != 2 or target_tensor.dim() != 2:
                    raise ValueError(
                        f'VFE input adaptation expects a 2D linear weight, got '
                        f'{tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}'
                    )
                if len(keep_indices) != target_tensor.shape[1]:
                    raise ValueError(
                        f'VFE SOURCE_KEEP_INDICES has {len(keep_indices)} entries, '
                        f'but target input width is {target_tensor.shape[1]}'
                    )
                if min(keep_indices) < 0 or max(keep_indices) >= source_tensor.shape[1]:
                    raise ValueError(
                        f'VFE SOURCE_KEEP_INDICES {keep_indices} exceed source input '
                        f'width {source_tensor.shape[1]}'
                    )
                adapted_tensor = source_tensor[:, keep_indices].contiguous()
                if adapted_tensor.shape != target_tensor.shape:
                    raise ValueError(
                        f'Adapted VFE tensor shape {tuple(adapted_tensor.shape)} does '
                        f'not match target {tuple(target_tensor.shape)}'
                    )
                adapted_state[tensor_key] = adapted_tensor
                _log_info(
                    f'[{log_prefix}] vfe input adapted: {tensor_key} '
                    f'{tuple(source_tensor.shape)} -> {tuple(adapted_tensor.shape)}; '
                    f'kept source columns={keep_indices}'
                )
        module.load_state_dict(adapted_state, strict=False)
        loaded_keys = set(adapted_state)
        missing_keys = [key for key in local_state if key not in loaded_keys]
        unexpected_keys = [key for key in source_state if key not in loaded_keys]
        load_stats[module_name] = {
            'source': len(source_state),
            'applied': len(adapted_state),
            'local': len(local_state),
            'missing': len(missing_keys),
            'unexpected': len(unexpected_keys),
        }
        _log_info(
            f'[{log_prefix}] {module_name}: source={len(source_state)}, '
            f'applied={len(adapted_state)}/{len(local_state)} tensors, '
            f'missing={len(missing_keys)}, unexpected_or_incompatible={len(unexpected_keys)}'
        )
        if missing_keys:
            _log_info(f'[{log_prefix}] {module_name} missing: {missing_keys[:8]}')
        if unexpected_keys:
            _log_info(f'[{log_prefix}] {module_name} unexpected_or_incompatible: {unexpected_keys[:8]}')

    bb3 = load_stats.get('backbone_3d', {'source': 0, 'applied': 0, 'local': 0})
    bb2 = load_stats.get('backbone_2d', {'source': 0, 'applied': 0, 'local': 0})
    _log_info(
        f'[{log_prefix}] SUMMARY_BACKBONE_LOAD: '
        f'backbone_3d applied={bb3["applied"]}/{bb3["local"]} from source={bb3["source"]}; '
        f'backbone_2d applied={bb2["applied"]}/{bb2["local"]} from source={bb2["source"]}'
    )
    if bb3['source'] > 0 and bb2['source'] > 0 and bb3['applied'] == bb3['local'] and bb2['applied'] == bb2['local']:
        _log_info(f'[{log_prefix}] SUMMARY: CNN_BACKBONES_LOAD_OK')
    branch['pretrained_load_stats'] = load_stats
    _log_info('=' * 78)
