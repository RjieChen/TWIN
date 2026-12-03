import numpy as np

from . import point_geometry_utils


class PointFeatureEncoder(object):
    def __init__(self, config, point_cloud_range=None):
        super().__init__()
        self.point_encoding_config = config
        assert list(self.point_encoding_config.src_feature_list[0:3]) == ['x', 'y', 'z']
        self.used_feature_list = self.point_encoding_config.used_feature_list
        self.src_feature_list = self.point_encoding_config.src_feature_list
        self.point_cloud_range = point_cloud_range

    @property
    def num_point_features(self):
        return getattr(self, self.point_encoding_config.encoding_type)(points=None)

    def forward(self, data_dict):
        """
        Args:
            data_dict:
                points: (N, 3 + C_in)
                ...
        Returns:
            data_dict:
                points: (N, 3 + C_out),
                use_lead_xyz: whether to use xyz as point-wise features
                ...
        """
        data_dict['points'], use_lead_xyz = getattr(self, self.point_encoding_config.encoding_type)(
            data_dict['points']
        )
        data_dict['use_lead_xyz'] = use_lead_xyz
       
        if self.point_encoding_config.get('filter_sweeps', False) and 'timestamp' in self.src_feature_list:
            max_sweeps = self.point_encoding_config.max_sweeps
            idx = self.src_feature_list.index('timestamp')
            dt = np.round(data_dict['points'][:, idx], 2)
            max_dt = sorted(np.unique(dt))[min(len(np.unique(dt))-1, max_sweeps-1)]
            data_dict['points'] = data_dict['points'][dt <= max_dt]
        
        return data_dict

    def absolute_coordinates_encoding(self, points=None):
        if points is None:
            num_output_features = len(self.used_feature_list)
            return num_output_features

        assert points.shape[-1] == len(self.src_feature_list)
        point_feature_list = [points[:, 0:3]]
        for x in self.used_feature_list:
            if x in ['x', 'y', 'z']:
                continue
            idx = self.src_feature_list.index(x)
            point_feature_list.append(points[:, idx:idx+1])
        point_features = np.concatenate(point_feature_list, axis=1)
        
        return point_features, True

    def extended_absolute_coordinates_encoding(self, points=None):
        """
        Raw lidar rows stay (N, len(src_feature_list)), typically 4 = x,y,z,intensity.
        Appends synthetic channels listed in used_feature_list (e.g. local_density, nx/ny/nz).
        """
        if points is None:
            return len(self.used_feature_list)

        assert points.shape[-1] == len(self.src_feature_list), (
            f'expected {len(self.src_feature_list)} raw channels, got {points.shape[-1]}'
        )

        ext_cfg = self.point_encoding_config.get('extended_features', {}) or {}
        ld_cfg = ext_cfg.get('LOCAL_DENSITY', {}) or {}
        n_cfg = ext_cfg.get('NORMAL', {}) or {}

        pieces = [points.astype(np.float32, copy=False)]
        extended_src = list(self.src_feature_list)

        if ld_cfg.get('ENABLED', False):
            vs = ld_cfg.get('VOXEL_SIZE', [0.2, 0.2, 0.25])
            dens = point_geometry_utils.compute_voxel_point_density(
                points[:, 0:3],
                self.point_cloud_range,
                vs,
                use_log1p=bool(ld_cfg.get('LOG1P', True)),
            )
            pieces.append(dens)
            extended_src.append('local_density')

        if n_cfg.get('ENABLED', False):
            knn = int(n_cfg.get('KNN', 20))
            flip_z = bool(n_cfg.get('FLIP_TO_POSITIVE_Z', True))
            normals = point_geometry_utils.compute_knn_normals(
                points[:, 0:3], knn=knn, flip_to_positive_z=flip_z
            )
            pieces.append(normals)
            extended_src.extend(['nx', 'ny', 'nz'])

        points_full = np.concatenate(pieces, axis=1)

        for name in self.used_feature_list:
            if name in ['x', 'y', 'z']:
                continue
            if name not in extended_src:
                raise ValueError(
                    f"used_feature_list contains '{name}' but it was not produced. "
                    f'Enable matching block in extended_features or remove from used_feature_list. '
                    f'Available: {extended_src}'
                )

        point_feature_list = [points_full[:, 0:3]]
        for x in self.used_feature_list:
            if x in ['x', 'y', 'z']:
                continue
            idx = extended_src.index(x)
            point_feature_list.append(points_full[:, idx:idx + 1])
        point_features = np.concatenate(point_feature_list, axis=1)

        return point_features, True
