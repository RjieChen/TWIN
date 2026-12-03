"""Checkpoint helpers for dual-branch detectors."""

import os

import torch

from pcdet.models.detectors.hmds_net import HMDSNet, TEACHER_MODULE_NAMES


def checkpoint_has_prefix_params(filename, prefix):
    if filename is None or not os.path.isfile(filename):
        return False
    ckpt = torch.load(filename, map_location='cpu')
    disk_state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    return any(str(k).startswith(prefix) for k in disk_state.keys())


def _remap_once_state_dict(disk_state):
    remapped = {name: {} for name in TEACHER_MODULE_NAMES}
    for k, v in disk_state.items():
        if k.startswith('backbone_3d.'):
            remapped['teacher_backbone_3d'][k[len('backbone_3d.'):]] = v
        elif k.startswith('backbone_2d.'):
            remapped['teacher_backbone_2d'][k[len('backbone_2d.'):]] = v
        elif k.startswith('vfe.'):
            remapped['teacher_vfe'][k[len('vfe.'):]] = v
        elif k.startswith('map_to_bev.'):
            remapped['teacher_map_to_bev'][k[len('map_to_bev.'):]] = v
    return remapped


def load_once_checkpoint_into_teacher_modules(detector, ckpt_path, prefix='DualDetector'):
    if ckpt_path is None or not str(ckpt_path):
        print(f'[{prefix}] TEACHER_CKPT not set; historic backbone weights are random.')
        return
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f'Historic checkpoint not found: {ckpt_path}')

    ckpt = torch.load(ckpt_path, map_location='cpu')
    disk_state = ckpt['model_state'] if isinstance(ckpt, dict) and 'model_state' in ckpt else ckpt
    remapped = _remap_once_state_dict(disk_state)

    n_disk_bb3 = sum(1 for k in disk_state if k.startswith('backbone_3d.'))
    n_disk_bb2 = sum(1 for k in disk_state if k.startswith('backbone_2d.'))

    loaded_counts = {}
    for name in TEACHER_MODULE_NAMES:
        mod = getattr(detector, name, None)
        if mod is None or len(remapped[name]) == 0:
            continue
        local_state = mod.state_dict()
        new_state = HMDSNet._adapt_spconv_weights(mod, local_state, remapped[name])
        mod.load_state_dict(new_state, strict=False)
        missing = local_state.keys() - new_state.keys()
        unexpected = new_state.keys() - local_state.keys()
        loaded_counts[name] = (len(new_state), len(local_state), len(missing), len(unexpected))

    sep = '=' * 78
    print(sep)
    print(f'[{prefix}][HistoricLoad] checkpoint:', ckpt_path)
    print(f'[{prefix}][HistoricLoad] disk tensors: backbone_3d={n_disk_bb3}, backbone_2d={n_disk_bb2}')
    for name, (loaded, total, miss, unex) in loaded_counts.items():
        print(f'[{prefix}][HistoricLoad] {name}: applied {loaded}/{total} (missing={miss}, unexpected={unex})')

    all_bb_ok = True
    bb3_keys = ('conv_input.0.weight', 'conv_out.0.weight')
    bb2_keys = ('blocks.0.1.weight',)
    mod3 = detector.teacher_backbone_3d
    mod2 = detector.teacher_backbone_2d
    adapted3 = HMDSNet._adapt_spconv_weights(mod3, mod3.state_dict(), remapped['teacher_backbone_3d'])
    adapted2 = HMDSNet._adapt_spconv_weights(mod2, mod2.state_dict(), remapped['teacher_backbone_2d'])
    for key in bb3_keys:
        if key not in adapted3:
            all_bb_ok = False
            continue
        ok, msg = HMDSNet._tensor_allclose(mod3.state_dict()[key], adapted3[key])
        print(f'[{prefix}][HistoricLoad] backbone_3d {"VERIFIED" if ok else "MISMATCH"}: `{key}` ({msg})')
        all_bb_ok = all_bb_ok and ok
    for key in bb2_keys:
        if key not in adapted2:
            all_bb_ok = False
            continue
        ok, msg = HMDSNet._tensor_allclose(mod2.state_dict()[key], adapted2[key])
        w = mod2.state_dict()[key]
        print(f'[{prefix}][HistoricLoad] backbone_2d {"VERIFIED" if ok else "MISMATCH"}: `{key}` ({msg}) in_ch={w.shape[1]}')
        all_bb_ok = all_bb_ok and ok
    if all_bb_ok and n_disk_bb3 > 0 and n_disk_bb2 > 0:
        print(f'[{prefix}][HistoricLoad] SUMMARY: HISTORIC_BACKBONE_LOAD_OK')
    print(sep)
