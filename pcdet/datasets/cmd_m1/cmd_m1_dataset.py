"""Supervised CMD RoboSense M1 adapter for the fixed annotation-budget experiment.

The supplied NPYs and JSON labels already share coordinates. In particular, do
not apply calib_to_ego again. The official CMD reader also loads NPYs directly.
"""
import copy
import pickle

import numpy as np

from ..dataset import DatasetTemplate


CATEGORY_MAPPING = {
    'Car': 'Car', 'Van': 'Truck', 'Tricycle': 'Truck', 'Truck': 'Truck',
    'Bus': 'Truck', 'Semi-Trailer towing vehicle': 'Truck',
    'Special Vehicles': 'Truck', 'Ped_adult': 'Pedestrian',
    'Ped_children': 'Pedestrian', 'ByCyc': 'Cyclist', 'MotorCyc': 'Cyclist',
}
CLASS_NAMES = ['Car', 'Truck', 'Pedestrian', 'Cyclist']
IOU_THRESHOLDS = {'Car': 0.5, 'Truck': 0.5, 'Pedestrian': 0.3, 'Cyclist': 0.3}


def load_m1_points(root, relative_path):
    # A deliberate allowlist prevents accidentally reading another LiDAR stream.
    if len(relative_path.split('/')) != 3 or relative_path.split('/')[1] != 'robosense':
        raise ValueError('Expected seqXX/robosense/NNNN.npy: ' + relative_path)
    points = np.load(root / relative_path, allow_pickle=False)
    if points.ndim != 2 or points.shape[1] != 5 or not np.isfinite(points).all():
        raise ValueError('Invalid M1 point cloud: ' + relative_path)
    radius = np.hypot(points[:, 0], points[:, 1])
    angle = np.arctan2(points[:, 1], points[:, 0])
    mask = (radius <= 150) & (angle >= -np.pi / 3) & (angle <= np.pi / 3)
    # The fifth stored feature is not used by any model. Keep raw intensity.
    return np.ascontiguousarray(points[mask, :4], dtype=np.float32)


class CMDM1Dataset(DatasetTemplate):
    def __init__(self, dataset_cfg, class_names, training=True, root_path=None, logger=None):
        super().__init__(dataset_cfg, class_names, training, root_path, logger)
        if dataset_cfg.SENSOR != 'robosense':
            raise ValueError('CMDM1Dataset only supports RoboSense M1')
        self.infos = []
        for path in dataset_cfg.INFO_PATH[self.mode]:
            with open(self.root_path / path, 'rb') as handle:
                self.infos.extend(pickle.load(handle))
        manifest = self.root_path / dataset_cfg.FRAME_LIST[self.mode]
        expected = manifest.read_text().splitlines()
        actual = [info['frame_id'] for info in self.infos]
        if actual != expected or len(set(actual)) != len(actual) or not actual:
            raise ValueError('Info records do not exactly match unique frame manifest')
        if training and any('annos' not in info for info in self.infos):
            raise ValueError('Supervised M1 training requires annotations for every frame')
        if logger:
            logger.info('CMD M1 %s: %d frames, manifest=%s', self.mode, len(self.infos), manifest)

    def __len__(self):
        return len(self.infos) * (self.total_epochs if self._merge_all_iters_to_one_epoch else 1)

    def __getitem__(self, index):
        info = self.infos[index % len(self.infos)]
        data = {'frame_id': info['frame_id'],
                'points': load_m1_points(self.root_path, info['lidar_path'])}
        if 'annos' in info:
            data['gt_boxes'] = info['annos']['boxes_7DoF'].copy()
            data['gt_names'] = info['annos']['name'].copy()
        return self.prepare_data(data)

    def evaluation(self, det_annos, class_names, **kwargs):
        if kwargs.get('eval_metric') != 'once':
            raise ValueError('Use the official CMD ONCE-style AP50 evaluator')
        if any('annos' not in info for info in self.infos):
            return 'No ground truth for this split', {}
        if [anno['frame_id'] for anno in det_annos] != [info['frame_id'] for info in self.infos]:
            raise ValueError('Predictions must exactly match evaluation manifest order')
        from ..once.once_eval.evaluation import get_evaluation_results
        gt = [{'name': info['annos']['name'].copy(),
               'boxes_3d': info['annos']['boxes_7DoF'].copy()} for info in self.infos]
        pred = copy.deepcopy(det_annos)
        for anno in pred:
            anno['boxes_3d'] = anno['boxes_lidar']
        return get_evaluation_results(gt, pred, classes=class_names,
                                      use_superclass=False, iou_thresholds=IOU_THRESHOLDS)
