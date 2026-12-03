"""Prepare the CMD-M1 20% split or extend an existing 20% split to 100%.

Generated files live under cmd_m1_20/ and cmd_m1_100/. Test labels are not read.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import fcntl
import json
import pickle

import numpy as np
import torch
from pcdet.datasets.cmd_m1.cmd_m1_dataset import CATEGORY_MAPPING, CLASS_NAMES, load_m1_points
from pcdet.ops.roiaware_pool3d import roiaware_pool3d_utils


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(path, rows):
    content = ''.join(row + '\n' for row in rows)
    if path.exists() and path.read_text() != content:
        raise ValueError('Refusing to change an existing manifest: ' + str(path))
    path.write_text(content)


def prepare_20(args):
    torch.set_num_threads(1)
    root = args.root.resolve()
    out = root / 'cmd_m1_20'
    out.mkdir(exist_ok=True)
    seqs = {split: (root / 'ImageSets' / (split + '.txt')).read_text().splitlines()
            for split in ['train', 'val', 'test']}
    assert [len(seqs[x]) for x in ['train', 'val', 'test']] == [30, 10, 10]
    assert len(set(sum(seqs.values(), []))) == 50
    report = {'protocol': 'CMD-M1 supervised, temporal 20%, frame_index % 5 == 0',
              'sensor': 'robosense', 'sequences': seqs, 'seeds': [666, 777, 888],
              'coordinate_policy': 'NPY and label JSON used directly; no repeated extrinsic transform',
              'point_features': 'float32 x,y,z,raw_intensity; stored fifth feature dropped',
              'test_labels_used': False, 'files': {}}
    all_frames = []
    for split, sequences in seqs.items():
        for seq in sequences:
            expected = ['%04d' % idx for idx in range(200)]
            points = sorted((root / ('seq' + seq) / 'robosense').glob('*.npy'))
            labels = sorted((root / 'label' / ('seq' + seq)).glob('*.json'))
            assert [p.stem for p in points] == expected, ('M1 frames missing', seq)
            # Presence only: do not read held-out test annotations.
            assert [p.stem for p in labels] == expected, ('labels missing', seq)
            all_frames.extend(p.relative_to(root).as_posix() for p in points)
    def audit_cloud(relative):
        array = np.load(root / relative, allow_pickle=False)
        if array.ndim != 2 or array.shape[1] != 5 or not np.isfinite(array).all() or not len(array):
            raise ValueError('Malformed/nonfinite/empty cloud: ' + relative)
        return len(array), str(array.dtype)
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        stats = list(executor.map(audit_cloud, all_frames))
    report['point_cloud_audit'] = {'frames': len(stats), 'nonfinite_or_malformed': 0,
        'total_points': sum(x[0] for x in stats), 'min_points': min(x[0] for x in stats),
        'max_points': max(x[0] for x in stats), 'dtypes': dict(Counter(x[1] for x in stats))}
    manifests = {}
    for split in ['train', 'val', 'test']:
        frames = ['seq%s/%04d' % (seq, idx) for seq in seqs[split] for idx in range(200)]
        if split == 'train':
            write_manifest(out / 'train_all.txt', frames)
            frames = [frame for frame in frames if int(frame.split('/')[1]) % 5 == 0]
        manifests[split] = frames
        write_manifest(out / (split + '.txt'), frames)
    assert [len(manifests[x]) for x in ['train', 'val', 'test']] == [1200, 2000, 2000]
    db_dir = out / 'gt_database'
    db_dir.mkdir(exist_ok=True)
    db_infos = {name: [] for name in CLASS_NAMES}

    def make_info(task):
        split, frame_id = task
        seq, frame = frame_id.split('/')
        lidar = seq + '/robosense/' + frame + '.npy'
        info = {'frame_id': frame_id, 'lidar_path': lidar}
        if split == 'test':
            return split, info, []
        label_path = root / 'label' / seq / (frame + '.json')
        items = json.loads(label_path.read_text())['items']
        boxes, names = [], []
        for item in items:
            boxes.append([*[item['position'][key] for key in 'xyz'],
                          *[item['dimension'][key] for key in 'xyz'], item['rotation']['z']])
            names.append(CATEGORY_MAPPING.get(item['categoryId'], 'DontCare'))
        boxes = np.array(boxes, dtype=np.float32).reshape(-1, 7)
        names = np.array(names, dtype='<U16')
        if not np.isfinite(boxes).all() or np.any(boxes[:, 3:6] <= 0):
            raise ValueError('Invalid boxes: ' + str(label_path))
        points = load_m1_points(root, lidar)
        indices = roiaware_pool3d_utils.points_in_boxes_cpu(
            torch.from_numpy(points[:, :3].copy()), torch.from_numpy(boxes)).numpy()
        counts = indices.sum(axis=1)
        # Match the official CMD reader: remove boxes with no M1 sector points.
        keep = counts > 0
        info['annos'] = {'name': names[keep], 'boxes_7DoF': boxes[keep],
                         'num_points_in_gt': counts[keep].astype(np.int32)}
        records = []
        if split == 'train':
            for idx in np.flatnonzero(keep):
                name = names[idx]
                if name not in CLASS_NAMES:
                    continue
                object_points = points[indices[idx] > 0].copy()
                # Only XYZ is made box-relative; never subtract dimensions/intensity.
                object_points[:, :3] -= boxes[idx, :3]
                path = db_dir / ('%s_%s_%s_%d.bin' % (seq, frame, name, idx))
                object_points.tofile(path)
                records.append({'name': str(name), 'path': path.relative_to(root).as_posix(),
                    'image_idx': frame_id, 'gt_idx': int(idx), 'box3d_lidar': boxes[idx],
                    'num_points_in_gt': int(counts[idx]), 'difficulty': 0})
        return split, info, records

    tasks = [(split, frame) for split, frames in manifests.items() for frame in frames]
    infos = {split: [] for split in manifests}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for idx, (split, info, records) in enumerate(executor.map(make_info, tasks)):
            infos[split].append(info)
            for record in records:
                db_infos[record['name']].append(record)
            if (idx + 1) % 400 == 0:
                print('prepared %d/%d' % (idx + 1, len(tasks)), flush=True)
    for split, records in infos.items():
        with open(out / ('infos_' + split + '.pkl'), 'wb') as handle:
            pickle.dump(records, handle)
    with open(out / 'dbinfos_train.pkl', 'wb') as handle:
        pickle.dump(db_infos, handle)
    report['frames'] = {split: len(rows) for split, rows in infos.items()}
    report['eligible_training_frames'] = 6000
    report['database_objects'] = {name: len(records) for name, records in db_infos.items()}
    report['annotation_counts'] = {split: dict(Counter(str(name) for info in rows
        for name in info.get('annos', {}).get('name', []))) for split, rows in infos.items() if split != 'test'}
    for path in [*sorted(out.glob('*.txt')), *sorted(out.glob('*.pkl')),
                 *sorted((root / 'ImageSets').glob('*.txt')),
                 *sorted((root / 'calib_to_ego').glob('*.txt')), args.once_ckpt]:
        report['files'][str(path)] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    (out / 'preparation_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({key: report[key] for key in ['point_cloud_audit', 'frames', 'database_objects', 'annotation_counts']}, indent=2))


def prepare_full(root, workers=4):
    root = Path(root).resolve()
    previous = root / 'cmd_m1_20'
    output = root / 'cmd_m1_100'
    output.mkdir(exist_ok=True)
    lock = (output / 'preparation.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    old_report = json.loads((previous / 'preparation_report.json').read_text())
    for filename, metadata in old_report['files'].items():
        if sha256(filename) != metadata['sha256']:
            raise ValueError('Existing 20% input/source changed: ' + filename)
    report_path = output / 'preparation_report.json'
    if report_path.exists():
        report = json.loads(report_path.read_text())
        for filename, metadata in report['files'].items():
            if sha256(filename) != metadata['sha256']:
                raise ValueError('Prepared 100% input changed: ' + filename)
        print('CMD M1 100% preparation already verified (6000 train frames).', flush=True)
        return report
    sequences = (root / 'ImageSets/train.txt').read_text().splitlines()
    frames = ['seq%s/%04d' % (seq, index) for seq in sequences for index in range(200)]
    if len(sequences) != 30 or len(set(frames)) != 6000:
        raise ValueError('Expected 30 official training sequences / 6000 unique frames')
    if frames != (previous / 'train_all.txt').read_text().splitlines():
        raise ValueError('Full training manifest differs from the existing official split')
    selected = (previous / 'train.txt').read_text().splitlines()
    if selected != [frame for frame in frames if int(frame.split('/')[1]) % 5 == 0]:
        raise ValueError('Existing 20% manifest does not match the fixed temporal subset')
    val_ids = set((previous / 'val.txt').read_text().splitlines())
    test_ids = set((previous / 'test.txt').read_text().splitlines())
    if set(frames) & (val_ids | test_ids):
        raise ValueError('Training/evaluation split overlap')
    with (previous / 'infos_train.pkl').open('rb') as handle:
        existing = {entry['frame_id']: entry for entry in pickle.load(handle)}
    if list(existing) != selected:
        raise ValueError('Existing 20% infos do not match their manifest')
    with (previous / 'dbinfos_train.pkl').open('rb') as handle:
        database = pickle.load(handle)
    for entries in database.values():
        if any(entry['image_idx'] not in existing for entry in entries):
            raise ValueError('Existing 20% database leaks outside the subset')
    write_manifest(output / 'train.txt', frames)
    database_dir = output / 'gt_database'
    database_dir.mkdir(exist_ok=True)
    torch.set_num_threads(1)

    def convert(frame_id):
        if frame_id in existing:
            return existing[frame_id], []
        sequence, frame = frame_id.split('/')
        relative = '%s/robosense/%s.npy' % (sequence, frame)
        label = root / 'label' / sequence / (frame + '.json')
        items = json.loads(label.read_text())['items']
        boxes = np.asarray([[*[item['position'][key] for key in 'xyz'],
                             *[item['dimension'][key] for key in 'xyz'], item['rotation']['z']]
                            for item in items], dtype=np.float32).reshape(-1, 7)
        names = np.asarray([CATEGORY_MAPPING.get(item['categoryId'], 'DontCare') for item in items],
                           dtype='<U16')
        if not np.isfinite(boxes).all() or (boxes[:, 3:6] <= 0).any():
            raise ValueError('Invalid training boxes: ' + frame_id)
        points = load_m1_points(root, relative)
        membership = roiaware_pool3d_utils.points_in_boxes_cpu(
            torch.from_numpy(points[:, :3].copy()), torch.from_numpy(boxes)).numpy()
        counts = membership.sum(axis=1)
        keep = counts > 0
        info = {'frame_id': frame_id, 'lidar_path': relative,
                'annos': {'name': names[keep], 'boxes_7DoF': boxes[keep],
                          'num_points_in_gt': counts[keep].astype(np.int32)}}
        records = []
        for index in np.flatnonzero(keep):
            name = str(names[index])
            if name not in CLASS_NAMES:
                continue
            object_points = points[membership[index] > 0].copy()
            object_points[:, :3] -= boxes[index, :3]
            path = database_dir / ('%s_%s_%s_%d.bin' % (sequence, frame, name, index))
            object_points.tofile(path)
            records.append({'name': name, 'path': path.relative_to(root).as_posix(),
                            'image_idx': frame_id, 'gt_idx': int(index), 'box3d_lidar': boxes[index],
                            'num_points_in_gt': int(counts[index]), 'difficulty': 0})
        return info, records

    infos = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for index, (info, records) in enumerate(executor.map(convert, frames), 1):
            infos.append(info)
            for record in records:
                database[record['name']].append(record)
            if index % 400 == 0:
                print('CMD M1 100%% prepared %d/6000 training frames' % index, flush=True)
    for name, content in [('infos_train.pkl', infos), ('dbinfos_train.pkl', database)]:
        destination = output / name
        temporary = destination.with_suffix('.pkl.tmp')
        with temporary.open('wb') as handle:
            pickle.dump(content, handle)
        temporary.replace(destination)
    report = {'protocol': 'CMD-M1 supervised 100%, all official training frames',
              'sensor': 'robosense', 'train_frames': 6000, 'val_frames': 2000,
              'reused_20pct_frames': len(existing), 'newly_prepared_frames': 6000 - len(existing),
              'validation_manifest': str(previous / 'val.txt'), 'test_labels_used': False,
              'coordinate_policy': old_report['coordinate_policy'],
              'point_features': old_report['point_features'],
              'database_policy': '100% train only; reuse 20% object files and add remaining 80%',
              'database_objects': {name: len(entries) for name, entries in database.items()},
              'annotation_counts': dict(Counter(str(name) for info in infos for name in info['annos']['name'])),
              'files': dict(old_report['files'])}
    for path in [output / 'train.txt', output / 'infos_train.pkl', output / 'dbinfos_train.pkl',
                 previous / 'preparation_report.json']:
        report['files'][str(path)] = {'sha256': sha256(path), 'bytes': path.stat().st_size}
    temporary_report = report_path.with_suffix('.json.tmp')
    temporary_report.write_text(json.dumps(report, indent=2) + '\n')
    temporary_report.replace(report_path)
    print('CMD M1 100% ready: 6000 training frames; validation unchanged.', flush=True)
    return report



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[2] / 'data/CMD')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--split', choices=['20', '100'], default='20',
                        help='100 extends a completed 20%% preparation (default: 20)')
    parser.add_argument('--once-ckpt', type=Path,
                        default=Path(__file__).resolve().parents[2] / 'pretrained_models/once_1M_ckpt.pth',
                        help='ONCE checkpoint recorded in the 20%% provenance report')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    if args.split == '20':
        prepare_20(args)
    else:
        prepare_full(args.root, args.workers)


if __name__ == '__main__':
    main()
