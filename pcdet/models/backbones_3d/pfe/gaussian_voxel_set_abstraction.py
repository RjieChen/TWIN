import torch
import torch.nn as nn

from pcdet.ops.pointnet2.pointnet2_batch import pointnet2_utils
from ....ops.pointnet2.pointnet2_stack import pointnet2_utils as pointnet2_stack_utils
from ....utils import common_utils


class GaussianVoxelSetAbstraction(nn.Module):
    """Gaussian Voxel Set Abstraction (G-VSA)."""

    def __init__(self, model_cfg, voxel_size, point_cloud_range, num_bev_features=None,
                 num_rawpoint_features=None, **kwargs):
        super().__init__()
        self.model_cfg = model_cfg
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range

        self.k = int(self.model_cfg.get('KNN_K', 32))
        self.search_radius = float(self.model_cfg.get('GAUSSIAN_RADIUS', 2.0))
        self.epsilon = float(self.model_cfg.get('GAUSSIAN_EPS', 1e-5))
        self.aggr_method = self.model_cfg.get('GAUSSIAN_AGGR', 'sum')
        self.normalize = bool(self.model_cfg.get('NORMALIZE', True))

        self.num_keypoints = int(self.model_cfg.NUM_KEYPOINTS)
        self.num_point_features = int(self.model_cfg.NUM_OUTPUT_FEATURES)
        self.num_point_features_before_fusion = self.num_point_features

        self.feature_sources = [s for s in self.model_cfg.FEATURES_SOURCE if s not in ['bev', 'raw_points']]
        if len(self.feature_sources) == 0:
            raise ValueError('GaussianVoxelSetAbstraction requires at least one valid source in FEATURES_SOURCE')

        # Input feature dimension per source for aggregation
        self.in_feature_dim = int(self.model_cfg.get('IN_FEATURE_DIM', 64))
        self.total_in_feature_dim = self.in_feature_dim * len(self.feature_sources)

        # Project aggregated features to expected output dimension
        self.out_layer = nn.Sequential(
            nn.Linear(self.total_in_feature_dim, self.num_point_features, bias=False),
            nn.BatchNorm1d(self.num_point_features),
            nn.ReLU()
        )

    @staticmethod
    def _knn_search(keypoints: torch.Tensor, raw_points: torch.Tensor, k: int):
        # keypoints: [B, N, 3], raw_points: [B, M, 3]
        if raw_points.shape[1] == 0:
            raise ValueError('raw_points is empty in GaussianVoxelSetAbstraction')
        # Fallback k-NN via ball_query with large radius
        idx = pointnet2_utils.ball_query(100.0, k, raw_points, keypoints)
        return idx

    def estimate_gaussian(self, keypoints: torch.Tensor, raw_points: torch.Tensor):
        # keypoints: [B, N, 3], raw_points: [B, M, 3]
        if raw_points.shape[1] == 0 or keypoints.shape[1] == 0:
            B, N = keypoints.shape[0], keypoints.shape[1]
            mu = torch.zeros((B, N, 3), device=keypoints.device, dtype=keypoints.dtype)
            cov = torch.eye(3, device=keypoints.device, dtype=keypoints.dtype).view(1, 1, 3, 3).repeat(B, N, 1, 1)
            inv_cov = cov.clone()
            return mu, cov, inv_cov

        # radius for local Gaussian estimation
        gauss_radius = min(self.search_radius, 0.8)
        idx_raw = pointnet2_utils.ball_query(gauss_radius, self.k, raw_points, keypoints)  # [B, N, K]

        # grouped_raw: [B, 3, N, K] -> [B, N, K, 3]
        grouped_raw = pointnet2_utils.grouping_operation(raw_points.transpose(1, 2).contiguous(), idx_raw)
        grouped_raw = grouped_raw.permute(0, 2, 3, 1).contiguous()

        # compute valid mask via distance threshold
        keypoints_exp = keypoints.unsqueeze(2)  # [B, N, 1, 3]
        dist_raw = torch.norm(grouped_raw - keypoints_exp, dim=-1)
        valid_mask = dist_raw <= gauss_radius

        valid_count = valid_mask.sum(dim=-1).clamp(min=1).unsqueeze(-1)
        mu = (grouped_raw * valid_mask.unsqueeze(-1).float()).sum(dim=2) / valid_count

        centered = grouped_raw - mu.unsqueeze(2)
        centered = centered * valid_mask.unsqueeze(-1).float()

        cov = torch.einsum('bnkc,bnkd->bncd', centered, centered)
        cov = cov / valid_count.clamp(min=1.0).unsqueeze(-1)
        cov = cov + self.epsilon * torch.eye(3, device=cov.device, dtype=cov.dtype).view(1, 1, 3, 3)

        try:
            inv_cov = torch.linalg.inv(cov)
        except RuntimeError:
            inv_cov = torch.linalg.pinv(cov)

        return mu, cov, inv_cov

    @staticmethod
    def _mahalanobis_distance_square(keypoints: torch.Tensor, inv_cov: torch.Tensor, voxel_centers: torch.Tensor):
        # keypoints: [B, N, 3], inv_cov: [B, N, 3, 3], voxel_centers: [B, L, 3]
        delta = voxel_centers.unsqueeze(1) - keypoints.unsqueeze(2)  # [B, N, L, 3]
        inv_cov_exp = inv_cov.unsqueeze(2)  # [B, N, 1, 3, 3]
        delta_exp = delta.unsqueeze(-1)  # [B, N, L, 3, 1]

        prod = torch.matmul(inv_cov_exp, delta_exp).squeeze(-1)  # [B, N, L, 3]
        maha2 = (delta * prod).sum(dim=-1)  # [B, N, L]
        return maha2

    def aggregate_features(self, keypoints, inv_cov, voxel_centers, voxel_features):
        B, N, _ = keypoints.shape
        C = voxel_features.shape[-1]

        max_voxels = 64
        idx_voxel = pointnet2_utils.ball_query(self.search_radius, max_voxels, voxel_centers, keypoints)  # [B, N, 64]

        grouped_voxel_centers = pointnet2_utils.grouping_operation(voxel_centers.transpose(1, 2).contiguous(), idx_voxel)
        grouped_voxel_centers = grouped_voxel_centers.permute(0, 2, 3, 1).contiguous()  # [B, N, 64, 3]

        grouped_voxel_features = pointnet2_utils.grouping_operation(voxel_features.transpose(1, 2).contiguous(), idx_voxel)
        grouped_voxel_features = grouped_voxel_features.permute(0, 2, 3, 1).contiguous()  # [B, N, 64, C]

        delta = grouped_voxel_centers - keypoints.unsqueeze(2)  # [B, N, 64, 3]
        inv_cov_exp = inv_cov.unsqueeze(2)  # [B, N, 1, 3, 3]
        delta_exp = delta.unsqueeze(-1)  # [B, N, 64, 3, 1]

        prod = torch.matmul(inv_cov_exp, delta_exp).squeeze(-1)  # [B, N, 64, 3]
        maha2 = (delta * prod).sum(dim=-1)  # [B, N, 64]

        owner_dist = torch.norm(delta, dim=-1)
        valid_mask = owner_dist <= self.search_radius

        weights = torch.exp(-0.5 * maha2) * valid_mask.float()

        weighted = grouped_voxel_features * weights.unsqueeze(-1)

        if self.aggr_method == 'max':
            out, _ = weighted.max(dim=2)
        else:
            out = weighted.sum(dim=2)

        if self.normalize:
            denom = weights.sum(dim=2).clamp(min=1e-8).unsqueeze(-1)
            out = out / denom

        return out

    def get_sampled_points(self, batch_dict):
        batch_size = batch_dict['batch_size']
        point_source = self.model_cfg.POINT_SOURCE

        if point_source == 'raw_points':
            src_pts = batch_dict['points'][:, 1:4]
            bs_idx = batch_dict['points'][:, 0].long()
        elif point_source == 'voxel_centers':
            src_pts = common_utils.get_voxel_centers(
                batch_dict['voxel_coords'][:, 1:4],
                downsample_times=1,
                voxel_size=self.voxel_size,
                point_cloud_range=self.point_cloud_range
            )
            bs_idx = batch_dict['voxel_coords'][:, 0].long()
        else:
            raise NotImplementedError

        keypoints_list = []
        for b in range(batch_size):
            bmask = bs_idx == b
            pts_b = src_pts[bmask]
            if pts_b.shape[0] == 0:
                continue

            if self.model_cfg.SAMPLE_METHOD == 'FPS':
                sample_idx = pointnet2_stack_utils.farthest_point_sample(pts_b.unsqueeze(0).contiguous(), self.num_keypoints).long()
                if pts_b.shape[0] < self.num_keypoints:
                    times = (self.num_keypoints + pts_b.shape[0] - 1) // pts_b.shape[0]
                    sample_idx = sample_idx[0, :pts_b.shape[0]].repeat(times)[:self.num_keypoints].unsqueeze(0)
                keypoints = pts_b[sample_idx[0]]
            else:
                raise NotImplementedError('SAMPLE_METHOD {} not supported'.format(self.model_cfg.SAMPLE_METHOD))

            batch_ids = keypoints.new_full((keypoints.shape[0], 1), b)
            keypoints_list.append(torch.cat((batch_ids, keypoints), dim=1))

        if len(keypoints_list) == 0:
            return torch.zeros((0, 4), device=src_pts.device)

        return torch.cat(keypoints_list, dim=0)

    def forward(self, batch_dict):
            keypoints = self.get_sampled_points(batch_dict)
            B = batch_dict['batch_size']

            key_xyz = keypoints[:, 1:4]
            key_bs = keypoints[:, 0].long()

            per_batch_keypoints = []
            for b in range(B):
                mask = key_bs == b
                per_batch_keypoints.append(key_xyz[mask])

            per_batch_raw_points = []
            raw_pts = batch_dict['points'][:, 1:4]
            raw_bs = batch_dict['points'][:, 0].long()
            for b in range(B):
                mask = raw_bs == b
                per_batch_raw_points.append(raw_pts[mask])

            # =========================================================
            # 1. 估计高斯协方差 (修正维度对齐)
            # =========================================================
            inv_cov_list = []
            for b in range(B):
                key_b = per_batch_keypoints[b]
                raw_b = per_batch_raw_points[b]
                
                # 直接调用，因为 estimate_gaussian 内部已经有了安全处理
                mu_b, cov_b, inv_cov_b = self.estimate_gaussian(key_b.unsqueeze(0), raw_b.unsqueeze(0))
                inv_cov_list.append(inv_cov_b[0])

            inv_cov = torch.cat(inv_cov_list, dim=0)

            per_batch_inv_cov = []
            for b in range(B):
                per_batch_inv_cov.append(inv_cov[key_bs == b])

            # =========================================================
            # 2. 多尺度高斯聚合 (修正维度对齐)
            # =========================================================
            baked_features_by_source = []
            for source_name in self.feature_sources:
                src_data = batch_dict['multi_scale_3d_features'][source_name]
                voxel_coords = src_data.indices
                voxel_feats = src_data.features

                baked_features = []
                for b in range(B):
                    b_voxel_mask = voxel_coords[:, 0] == b
                    centers_b = common_utils.get_voxel_centers(
                        voxel_coords[b_voxel_mask, 1:4],
                        downsample_times=int(self.model_cfg.SA_LAYER.get(source_name, {}).get('DOWNSAMPLE_FACTOR', 1)),
                        voxel_size=self.voxel_size,
                        point_cloud_range=self.point_cloud_range,
                    )
                    feats_b = voxel_feats[b_voxel_mask]
                    key_b = per_batch_keypoints[b]
                    inv_cov_b = per_batch_inv_cov[b]

                    # 情况1: 如果这个batch连关键点都没有，那自然什么都不用append
                    if key_b.shape[0] == 0:
                        continue

                    # 情况2: 有关键点，但是周围没有体素特征。需要填充 0 占位！
                    if centers_b.shape[0] == 0:
                        baked_features.append(torch.zeros((key_b.shape[0], self.in_feature_dim), device=keypoints.device))
                        continue

                    # 正常高斯聚合
                    aggregated_b = self.aggregate_features(
                        key_b.unsqueeze(0), inv_cov_b.unsqueeze(0),
                        centers_b.unsqueeze(0), feats_b.unsqueeze(0)
                    )  # [1, nb, C]
                    
                    baked_features.append(aggregated_b[0])

                # 将该尺度下所有 batch 的特征拼接
                if len(baked_features) > 0:
                    point_features_source = torch.cat(baked_features, dim=0)  # [N_total, C]
                else:
                    point_features_source = torch.zeros((keypoints.shape[0], self.in_feature_dim), device=keypoints.device)

                baked_features_by_source.append(point_features_source)

            # =========================================================
            # 3. 拼接所有尺度并输出
            # =========================================================
            if len(baked_features_by_source) > 0:
                point_features = torch.cat(baked_features_by_source, dim=1)  # [N_total, total_C]
            else:
                point_features = torch.zeros((keypoints.shape[0], self.total_in_feature_dim), device=keypoints.device)

            point_features = self.out_layer(point_features)  # [N_total, num_point_features]

            batch_dict['point_features_before_fusion'] = point_features
            batch_dict['point_features'] = point_features
            batch_dict['point_coords'] = keypoints

            return batch_dict