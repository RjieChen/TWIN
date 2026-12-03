import torch.nn as nn
import torch
import torch.nn.functional as F
from ...ops.pointnet2.pointnet2_stack import pointnet2_modules as pointnet2_stack_modules
from ...utils import common_utils
from .roi_head_template import RoIHeadTemplate


class PVRCNNHead(RoIHeadTemplate):
    def __init__(self, input_channels, model_cfg, num_class=1, **kwargs):
        super().__init__(num_class=num_class, model_cfg=model_cfg)
        self.model_cfg = model_cfg

        self.roi_grid_pool_layer, num_c_out = pointnet2_stack_modules.build_local_aggregation_module(
            input_channels=input_channels, config=self.model_cfg.ROI_GRID_POOL
        )

        # ROI grid MLP for explicit relative position encoding (PV-RCNN style)
        in_channel_roi = int(getattr(self.model_cfg.ROI_GRID_POOL, 'IN_CHANNEL', input_channels))
        self.roi_grid_in_channel = in_channel_roi
        self.roi_grid_mlp = nn.Sequential(
            nn.Linear(in_channel_roi + 3, in_channel_roi, bias=False),
            nn.BatchNorm1d(in_channel_roi),
            nn.ReLU(),
            nn.Linear(in_channel_roi, in_channel_roi, bias=False),
            nn.BatchNorm1d(in_channel_roi),
            nn.ReLU(),
        )

        GRID_SIZE = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        pre_channel = GRID_SIZE * GRID_SIZE * GRID_SIZE * num_c_out

        shared_fc_list = []
        for k in range(0, self.model_cfg.SHARED_FC.__len__()):
            shared_fc_list.extend([
                nn.Conv1d(pre_channel, self.model_cfg.SHARED_FC[k], kernel_size=1, bias=False),
                nn.BatchNorm1d(self.model_cfg.SHARED_FC[k]),
                nn.ReLU()
            ])
            pre_channel = self.model_cfg.SHARED_FC[k]

            if k != self.model_cfg.SHARED_FC.__len__() - 1 and self.model_cfg.DP_RATIO > 0:
                shared_fc_list.append(nn.Dropout(self.model_cfg.DP_RATIO))

        self.shared_fc_layer = nn.Sequential(*shared_fc_list)
        # RCNN shared 特征维度（与 CLS_FC / REG_FC 输入一致）
        self._shared_rcnn_feat_dim = int(pre_channel)

        self.cls_layers = self.make_fc_layers(
            input_channels=pre_channel, output_channels=self.num_class, fc_list=self.model_cfg.CLS_FC
        )
        # 分类头最后一层 Conv 之前的通道数（任务解耦对齐特征维度）
        self._cls_branch_feat_dim = int(self.cls_layers[-1].in_channels)
        self.reg_layers = self.make_fc_layers(
            input_channels=pre_channel,
            output_channels=self.box_coder.code_size * self.num_class,
            fc_list=self.model_cfg.REG_FC
        )
        # 可选：跨密度原型对齐 Loss（仅当配置 PROTOTYPE_ALIGN_LOSS.ENABLED=True 时参与训练）
        _pal = getattr(self.model_cfg, 'PROTOTYPE_ALIGN_LOSS', None)
        self.prototype_align_loss_enabled = _pal is not None and bool(getattr(_pal, 'ENABLED', False))
        self.prototype_align_lambda = float(getattr(_pal, 'LAMBDA', 0.1)) if _pal is not None else 0.1
        self.prototype_dense_azimuth_deg = float(getattr(_pal, 'DENSE_AZIMUTH_DEG', 20.0)) if _pal is not None else 20.0
        self.prototype_min_samples = int(getattr(_pal, 'MIN_SAMPLES', 2)) if _pal is not None else 2
        # 调 LAMBDA 时观察 raw：PRINT_RAW_LOSS=True；PRINT_RAW_LOSS_EVERY=0 表示每个 iter 都打印
        self.prototype_align_print_raw = bool(getattr(_pal, 'PRINT_RAW_LOSS', True)) if _pal is not None else False
        self.prototype_align_print_every = int(getattr(_pal, 'PRINT_RAW_LOSS_EVERY', 50)) if _pal is not None else 50
        self._prototype_align_print_counter = 0
        # cosine: 直接在 shared 特征上做余弦对齐；
        # asymmetric_projection: 稀疏侧经轻量 Projector 再与稠密 detach 原型做余弦（训练专用，推理不调用）；
        # kl_logits: 稠密/稀疏 Logit 分布 KL
        self.prototype_align_type = str(getattr(_pal, 'ALIGN_TYPE', 'cosine')).lower() if _pal is not None else 'cosine'
        self.prototype_kl_temperature = float(getattr(_pal, 'KL_TEMPERATURE', 1.0)) if _pal is not None else 1.0
        self.rcnn_cls_loss_name = str(self.model_cfg.LOSS_CONFIG.CLS_LOSS)
        # asymmetric_projection 专用（仅 compute_projected_class_balanced_alignment_loss 使用；其它 ALIGN_TYPE 忽略）
        # 支持 linear | sqrt | average
        self.asym_proj_class_weight_mode = (
            str(getattr(_pal, 'CLASS_WEIGHT_MODE', 'linear')).lower() if _pal is not None else 'linear'
        )
        self.asym_proj_residual = bool(getattr(_pal, 'RESIDUAL_PROJECTOR', False)) if _pal is not None else False
        # True：对比/对齐仅在 cls 头倒数第二层特征上做，回归仍用 shared；False：对齐用 shared 特征
        self.task_decouple_align = bool(getattr(_pal, 'TASK_DECOUPLE_ALIGN', False)) if _pal is not None else False

        # 非对称映射头：仅 asymmetric_projection 且启用对齐时创建（不参与推理分支）
        # 任务解耦时对齐在 cls 分支隐藏维，Projector 输入维为 _cls_branch_feat_dim
        if self.prototype_align_loss_enabled and self.prototype_align_type == 'asymmetric_projection':
            d = self._cls_branch_feat_dim if self.task_decouple_align else self._shared_rcnn_feat_dim
            # 使用 LayerNorm 而非 BatchNorm1d：每类稠密/稀疏原型聚合后常为 batch=1，BN 方差不稳定
            self.density_projector = nn.Sequential(
                nn.Linear(d, d),
                nn.LayerNorm(d),
                nn.ReLU(inplace=True),
                nn.Linear(d, d),
            )
            for m in self.density_projector.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_normal_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
        else:
            self.density_projector = None

        self.init_weights(weight_init='xavier')

    def init_weights(self, weight_init='xavier'):
        if weight_init == 'kaiming':
            init_func = nn.init.kaiming_normal_
        elif weight_init == 'xavier':
            init_func = nn.init.xavier_normal_
        elif weight_init == 'normal':
            init_func = nn.init.normal_
        else:
            raise NotImplementedError

        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Conv1d):
                if weight_init == 'normal':
                    init_func(m.weight, mean=0, std=0.001)
                else:
                    init_func(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        nn.init.normal_(self.reg_layers[-1].weight, mean=0, std=0.001)

    def compute_class_balanced_prototype_alignment_loss(
        self, shared_features, rois, roi_labels, cls_preds, dense_azimuth_deg=20.0, min_samples=2
    ):
        """
        计算基于类别占比加权的跨密度特征对齐 Loss。
        shared_features: [N, 256] RoI pooling 经过 MLP 后的特征
        rois: [N, 7] Proposal 框坐标 (x, y, z, ...)
        roi_labels: [N] Proposal 的类别标签 (0为背景)
        cls_preds: [N, num_classes] 分类预测的 Logits
        dense_azimuth_deg: 中心高密度扇区半角（度），总宽度为 2 * dense_azimuth_deg
        min_samples: 稠密/稀疏区每类至少样本数才计算原型
        """
        # 1. 划分阵营：利用 azimuth (方位角) 判断是否在中心高密度 ROI 内
        is_dense, is_sparse = self._prototype_align_region_masks(rois, dense_azimuth_deg)

        # 2. 将 cls_preds 转化为 0~1 的置信度 (取对应预测类别的最高分)
        scores = torch.sigmoid(cls_preds).max(dim=-1)[0]

        loss_align_total = shared_features.new_zeros(())
        MIN_SAMPLES = min_samples

        # 3. 计算前景有效目标总数（用于类平衡加权）
        valid_foreground_mask = (roi_labels > 0)
        total_valid_objects = valid_foreground_mask.sum().float()

        if total_valid_objects == 0:
            return shared_features.new_zeros(())

        unique_classes = torch.unique(roi_labels[valid_foreground_mask])

        # 4. 逐类别计算对齐 Loss
        for cls_id in unique_classes:
            num_cls_objects = (roi_labels == cls_id).sum().float()
            # 核心创新：计算该类别在本 Batch 的占比作为权重
            class_weight = num_cls_objects / total_valid_objects

            mask_dense = is_dense & (roi_labels == cls_id)
            mask_sparse = is_sparse & (roi_labels == cls_id)

            if mask_dense.sum() >= MIN_SAMPLES and mask_sparse.sum() >= MIN_SAMPLES:
                feat_dense = shared_features[mask_dense]
                feat_sparse = shared_features[mask_sparse]
                score_dense = scores[mask_dense].unsqueeze(-1)

                # 稠密区原型 (师傅)：用网络预测置信度进行加权求和，阻断梯度
                weight_dense = score_dense / (score_dense.sum() + 1e-6)
                prototype_dense = (feat_dense * weight_dense).sum(dim=0, keepdim=True).detach()

                # 稀疏区原型 (徒弟)：简单均值
                prototype_sparse = feat_sparse.mean(dim=0, keepdim=True)

                # 计算 Cosine Loss
                cos_sim = F.cosine_similarity(prototype_dense, prototype_sparse, dim=-1)
                cls_align_loss = 1.0 - cos_sim.squeeze()

                # 累加：单类Loss * 类别样本占比
                loss_align_total = loss_align_total + (cls_align_loss * class_weight)

        return loss_align_total

    def compute_projected_class_balanced_alignment_loss(
        self,
        shared_features,
        rois,
        roi_labels,
        cls_preds,
        dense_azimuth_deg=20.0,
        min_samples=2,
        class_weight_mode=None,
        residual_projector=None,
    ):
        """
        类平衡 + 方位稠密/稀疏划分 + 非对称映射。
        class_weight_mode: 'linear'（n/N）| 'sqrt'（√n/√N）| 'average'（参与对齐类别等权平均），由 cfg PROTOTYPE_ALIGN_LOSS.CLASS_WEIGHT_MODE 传入。
        residual_projector: False 时仅用 projector 输出；True 时为 raw + projector(raw)，由 cfg RESIDUAL_PROJECTOR 传入。
        """
        if self.density_projector is None:
            return shared_features.new_zeros(())

        cw_mode = (class_weight_mode if class_weight_mode is not None else self.asym_proj_class_weight_mode).lower()
        use_residual = self.asym_proj_residual if residual_projector is None else bool(residual_projector)

        is_dense, is_sparse = self._prototype_align_region_masks(rois, dense_azimuth_deg)
        scores = torch.sigmoid(cls_preds).max(dim=-1)[0]

        loss_align_total = shared_features.new_zeros(())
        MIN_SAMPLES = min_samples

        valid_foreground_mask = roi_labels > 0
        total_valid_objects = valid_foreground_mask.sum().float()
        if total_valid_objects == 0:
            return loss_align_total

        unique_classes = torch.unique(roi_labels[valid_foreground_mask])
        sqrt_total = torch.sqrt(total_valid_objects)

        # average: 仅对本 iter 内满足 dense/sparse 双侧最小样本数的类别做等权平均
        num_active_classes = 0
        if cw_mode == 'average':
            for cls_id in unique_classes:
                mask_dense = is_dense & (roi_labels == cls_id)
                mask_sparse = is_sparse & (roi_labels == cls_id)
                if mask_dense.sum() >= MIN_SAMPLES and mask_sparse.sum() >= MIN_SAMPLES:
                    num_active_classes += 1
            if num_active_classes == 0:
                return loss_align_total
            avg_class_weight = shared_features.new_tensor(1.0 / float(num_active_classes))

        for cls_id in unique_classes:
            num_cls_objects = (roi_labels == cls_id).sum().float()
            if cw_mode == 'sqrt':
                class_weight = torch.sqrt(num_cls_objects) / sqrt_total
            elif cw_mode == 'average':
                class_weight = avg_class_weight
            else:
                # 默认 linear：与原版绝对占比一致；未知关键字回退 linear
                class_weight = num_cls_objects / total_valid_objects

            mask_dense = is_dense & (roi_labels == cls_id)
            mask_sparse = is_sparse & (roi_labels == cls_id)

            if mask_dense.sum() >= MIN_SAMPLES and mask_sparse.sum() >= MIN_SAMPLES:
                feat_dense = shared_features[mask_dense]
                feat_sparse = shared_features[mask_sparse]
                score_dense = scores[mask_dense].unsqueeze(-1)

                weight_dense = score_dense / (score_dense.sum() + 1e-6)
                prototype_dense = (feat_dense * weight_dense).sum(dim=0, keepdim=True).detach()

                prototype_sparse_raw = feat_sparse.mean(dim=0, keepdim=True)
                delta_feature = self.density_projector(prototype_sparse_raw)
                if use_residual:
                    prototype_sparse_projected = prototype_sparse_raw + delta_feature
                else:
                    prototype_sparse_projected = delta_feature

                cos_sim = F.cosine_similarity(prototype_dense, prototype_sparse_projected, dim=-1)
                cls_align_loss = 1.0 - cos_sim.squeeze()
                loss_align_total = loss_align_total + (cls_align_loss * class_weight)

        return loss_align_total

    @staticmethod
    def _prototype_align_region_masks(rois, dense_azimuth_deg):
        x, y = rois[:, 0], rois[:, 1]
        azimuth = torch.atan2(y, x) * 180 / 3.14159
        is_dense = (azimuth > -dense_azimuth_deg) & (azimuth < dense_azimuth_deg)
        is_sparse = ~is_dense
        return is_dense, is_sparse

    @staticmethod
    def _kl_independent_binary(p_teacher, logits_student_agg):
        """KL( product Bernoulli(p_teacher) || product Bernoulli(sigmoid(logits_student_agg)) ). 各维独立。"""
        eps = 1e-6
        q = torch.sigmoid(logits_student_agg).clamp(eps, 1.0 - eps)
        p = p_teacher.clamp(eps, 1.0 - eps)
        return (p * torch.log(p / q) + (1.0 - p) * torch.log((1.0 - p) / (1.0 - q))).sum()

    def compute_class_balanced_logit_kl_alignment_loss(
        self, cls_preds, rois, roi_labels, dense_azimuth_deg=20.0, min_samples=2, temperature=1.0
    ):
        """
        稠密区教师分布（detach）与稀疏区学生分布的 KL，仅在 Logit/概率空间对齐语义。
        CrossEntropy: softmax 分布 KL；BinaryCrossEntropy: 各类独立 Bernoulli 的 KL 之和。
        """
        is_dense, is_sparse = self._prototype_align_region_masks(rois, dense_azimuth_deg)
        scores = torch.sigmoid(cls_preds).max(dim=-1)[0]

        loss_total = cls_preds.new_zeros(())
        T = max(temperature, 1e-6)

        valid_foreground_mask = roi_labels > 0
        total_valid_objects = valid_foreground_mask.sum().float()
        if total_valid_objects == 0:
            return loss_total

        unique_classes = torch.unique(roi_labels[valid_foreground_mask])
        use_ce = self.rcnn_cls_loss_name == 'CrossEntropy'

        for cls_id in unique_classes:
            num_cls_objects = (roi_labels == cls_id).sum().float()
            class_weight = num_cls_objects / total_valid_objects

            mask_dense = is_dense & (roi_labels == cls_id)
            mask_sparse = is_sparse & (roi_labels == cls_id)

            if mask_dense.sum() < min_samples or mask_sparse.sum() < min_samples:
                continue

            logits_d = cls_preds[mask_dense] / T
            logits_s = cls_preds[mask_sparse] / T
            w = scores[mask_dense].unsqueeze(-1)

            if use_ce:
                prob_t = (F.softmax(logits_d, dim=-1) * w).sum(dim=0) / (w.sum() + 1e-6)
                prob_t = prob_t.detach().clamp(min=1e-6)
                log_q = F.log_softmax(logits_s.mean(dim=0, keepdim=True), dim=-1)
                # KL(prob_t || softmax(mean sparse)): batchmean 对单向量等价于 sum 一项
                kl = F.kl_div(log_q, prob_t.unsqueeze(0), reduction='sum')
            else:
                prob_t = (torch.sigmoid(logits_d) * w).sum(dim=0) / (w.sum() + 1e-6)
                prob_t = prob_t.detach()
                logits_s_agg = logits_s.mean(dim=0)
                kl = self._kl_independent_binary(prob_t, logits_s_agg)

            loss_total = loss_total + kl * class_weight

        return loss_total

    def roi_grid_pool(self, batch_dict):
        """
        Args:
            batch_dict:
                batch_size:
                rois: (B, num_rois, 7 + C)
                point_coords: (num_points, 4)  [bs_idx, x, y, z]
                point_features: (num_points, C)
                point_cls_scores: (N1 + N2 + N3 + ..., 1)
                point_part_offset: (N1 + N2 + N3 + ..., 3)
        Returns:

        """
        batch_size = batch_dict['batch_size']
        rois = batch_dict['rois']
        point_coords = batch_dict['point_coords']
        point_features = batch_dict['point_features']

        point_features = point_features * batch_dict['point_cls_scores'].view(-1, 1)

        global_roi_grid_points, local_roi_grid_points = self.get_global_grid_points_of_roi(
            rois, grid_size=self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        )  # (BxN, 6x6x6, 3)
        global_roi_grid_points = global_roi_grid_points.view(batch_size, -1, 3)  # (B, Nx6x6x6, 3)

        xyz = point_coords[:, 1:4]
        xyz_batch_cnt = xyz.new_zeros(batch_size).int()
        batch_idx = point_coords[:, 0]
        for k in range(batch_size):
            xyz_batch_cnt[k] = (batch_idx == k).sum()

        new_xyz = global_roi_grid_points.view(-1, 3)
        new_xyz_batch_cnt = xyz.new_zeros(batch_size).int().fill_(global_roi_grid_points.shape[1])
        pooled_points, pooled_features = self.roi_grid_pool_layer(
            xyz=xyz.contiguous(),
            xyz_batch_cnt=xyz_batch_cnt,
            new_xyz=new_xyz,
            new_xyz_batch_cnt=new_xyz_batch_cnt,
            features=point_features.contiguous(),
        )  # (M1 + M2 ..., C)

        pooled_features = pooled_features.view(
            -1, self.model_cfg.ROI_GRID_POOL.GRID_SIZE ** 3,
            pooled_features.shape[-1]
        )  # (BxN, 6x6x6, C)
        return pooled_features

    def _gaussian_roi_grid_pool(self, batch_dict):
        """
        GaussianRoIGridPooling (Gaussian splatting) as an alternative to ball_query based grid pooling.

        It aggregates point-wise features inside each RoI to fixed 6x6x6 grid points in the RoI local
        coordinate system, with adaptive per-point bandwidth sigma_j computed from kNN distances.
        Output shape is kept identical to roi_grid_pool: (BxN, 6x6x6, C).
        """
        batch_size = batch_dict['batch_size']
        rois = batch_dict['rois']  # (B, num_rois, 7 + C)
        point_coords = batch_dict['point_coords']  # (num_points, 4) [bs_idx, x, y, z]
        point_features = batch_dict['point_features']  # (num_points, C)

        point_features = point_features * batch_dict['point_cls_scores'].view(-1, 1)

        grid_size = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        num_rois = rois.shape[1]

        # (BxN, 216, 3) in global and local (aligned to roi yaw and centered at roi center)
        _, local_roi_grid_points = self.get_global_grid_points_of_roi(rois, grid_size=grid_size)
        local_roi_grid_points = local_roi_grid_points.view(-1, grid_size ** 3, 3).contiguous()

        rois_flat = rois.view(-1, rois.shape[-1]).contiguous()
        roi_centers = rois_flat[:, 0:3]
        roi_dims = rois_flat[:, 3:6].clamp(min=1e-3)  # (dx, dy, dz)
        roi_yaw = rois_flat[:, 6]

        # Configs (all optional with safe defaults)
        gauss_cfg = getattr(self.model_cfg, 'GAUSSIAN_POOL', None)
        max_points = int(getattr(gauss_cfg, 'MAX_POINTS_PER_ROI', 512)) if gauss_cfg is not None else 512
        knn_k = int(getattr(gauss_cfg, 'KNN_K', 8)) if gauss_cfg is not None else 8
        knn_k = max(1, knn_k)
        sigma_min = float(getattr(gauss_cfg, 'SIGMA_MIN', 0.05)) if gauss_cfg is not None else 0.05
        sigma_max = float(getattr(gauss_cfg, 'SIGMA_MAX', 2.0)) if gauss_cfg is not None else 2.0
        normalize_weights = bool(getattr(gauss_cfg, 'NORMALIZE_WEIGHTS', True)) if gauss_cfg is not None else True
        eps = float(getattr(gauss_cfg, 'EPS', 1e-6)) if gauss_cfg is not None else 1e-6
        expand_ratio = float(getattr(gauss_cfg, 'EXPAND_RATIO', 1.1)) if gauss_cfg is not None else 1.1
        empty_weight_thresh = float(getattr(gauss_cfg, 'EMPTY_WEIGHT_THRESH', 1e-8)) if gauss_cfg is not None else 1e-8

        # Split points by batch once, to avoid repeated global filtering inside the roi-loop
        xyz = point_coords[:, 1:4].contiguous()
        batch_idx = point_coords[:, 0].long()
        pts_xyz_by_b = []
        pts_feat_by_b = []
        for b in range(batch_size):
            mask_b = (batch_idx == b)
            pts_xyz_by_b.append(xyz[mask_b])
            pts_feat_by_b.append(point_features[mask_b])

        # Output tensor: (R, 216, C)
        R = rois_flat.shape[0]
        C = point_features.shape[1]
        pooled = point_features.new_zeros((R, grid_size ** 3, C))

        roi_batch_ids = torch.arange(batch_size, device=rois.device).view(-1, 1).repeat(1, num_rois).view(-1)

        for r in range(R):
            b = int(roi_batch_ids[r].item())
            pts_xyz = pts_xyz_by_b[b]
            pts_feat = pts_feat_by_b[b]
            if pts_xyz.numel() == 0:
                continue

            # Transform points to RoI local coordinate system: translate then rotate by -yaw
            local_pts = pts_xyz - roi_centers[r].view(1, 3)
            local_pts = common_utils.rotate_points_along_z(local_pts.view(1, -1, 3), (-roi_yaw[r]).view(1)).view(-1, 3)

            half = (roi_dims[r] / 2.0 * expand_ratio).view(1, 3)
            
            inside_mask = (local_pts[:, 0].abs() <= half[:, 0]) & (local_pts[:, 1].abs() <= half[:, 1]) & (local_pts[:, 2].abs() <= half[:, 2])
            if inside_mask.sum().item() == 0:
                continue

            local_pts = local_pts[inside_mask]
            local_feat = pts_feat[inside_mask]

            # Cap points per RoI to control memory/time (sample without replacement)
            M = local_pts.shape[0]
            if M > max_points:
                idx = torch.randperm(M, device=local_pts.device)[:max_points]
                local_pts = local_pts[idx]
                local_feat = local_feat[idx]
                M = max_points

            if M == 0:
                continue

            # Compute adaptive sigma_j from kNN average distance (exclude self)
            # dist: (M, M). For robustness, use topk on squared distances.
            if M == 1:
                sigma = local_pts.new_full((1,), sigma_max)
            else:
                # torch.cdist is relatively optimized and keeps code simple; M is capped by max_points
                dist = torch.cdist(local_pts, local_pts, p=2)  # (M, M)
                # exclude self by setting diagonal to inf, then take k smallest
                diag_idx = torch.arange(M, device=dist.device)
                dist[diag_idx, diag_idx] = float('inf')
                k_eff = min(knn_k, M - 1)
                nn_dist, _ = torch.topk(dist, k=k_eff, dim=1, largest=False, sorted=False)  # (M, k_eff)
                sigma = nn_dist.mean(dim=1).clamp(min=sigma_min, max=sigma_max)  # (M,)

            G = local_roi_grid_points[r]  # (216, 3)
            # Compute Gaussian weights between grid points and local points: (216, M)
            diff = local_pts.unsqueeze(0) - G.unsqueeze(1)  # (216, M, 3)
            d2 = (diff ** 2).sum(dim=-1)  # (216, M)
            denom = 2.0 * (sigma.view(1, -1) ** 2 + eps)
            W = torch.exp(-d2 / denom)  # (216, M)
            raw_w_sum = W.sum(dim=1)  # (216,)

            if normalize_weights:
                W = W / (W.sum(dim=1, keepdim=True) + eps)

            # 2. 特征扩展与相对位置拼接
            M, C = local_feat.shape
            assert C == self.roi_grid_in_channel, \
                f"Expected local_feat channels ({C}) == IN_CHANNEL ({self.roi_grid_in_channel})"

            local_feat_expand = local_feat.unsqueeze(0).expand(G.shape[0], -1, -1)  # (216, M, C)
            feat_with_pos = torch.cat((local_feat_expand, diff), dim=-1)  # (216, M, C+3)

            # 3. MLP 提取非线性位置信息
            transformed = self.roi_grid_mlp(feat_with_pos.reshape(-1, C + 3))  # (216*M, C)
            transformed_feat = transformed.view(G.shape[0], M, C)  # (216, M, C)

            # 4. 高斯调制 + max pooling
            weighted_feat = transformed_feat * W.unsqueeze(-1)  # (216, M, C)
            pooled_r = weighted_feat.sum(dim=1)  # (216, C) 


            # 5. 空网格保护 （W全零时置零）
            empty_grid = raw_w_sum <= empty_weight_thresh
            if empty_grid.any():
                pooled_r[empty_grid] = 0.0

            pooled[r] = pooled_r

        pooled = pooled.view(-1, grid_size ** 3, C)
        return pooled

    def get_global_grid_points_of_roi(self, rois, grid_size):
        rois = rois.view(-1, rois.shape[-1])
        batch_size_rcnn = rois.shape[0]

        local_roi_grid_points = self.get_dense_grid_points(rois, batch_size_rcnn, grid_size)  # (B, 6x6x6, 3)
        global_roi_grid_points = common_utils.rotate_points_along_z(
            local_roi_grid_points.clone(), rois[:, 6]
        ).squeeze(dim=1)
        global_center = rois[:, 0:3].clone()
        global_roi_grid_points += global_center.unsqueeze(dim=1)
        return global_roi_grid_points, local_roi_grid_points

    @staticmethod
    def get_dense_grid_points(rois, batch_size_rcnn, grid_size):
        faked_features = rois.new_ones((grid_size, grid_size, grid_size))
        dense_idx = faked_features.nonzero()  # (N, 3) [x_idx, y_idx, z_idx]
        dense_idx = dense_idx.repeat(batch_size_rcnn, 1, 1).float()  # (B, 6x6x6, 3)

        local_roi_size = rois.view(batch_size_rcnn, -1)[:, 3:6]
        roi_grid_points = (dense_idx + 0.5) / grid_size * local_roi_size.unsqueeze(dim=1) \
                          - (local_roi_size.unsqueeze(dim=1) / 2)  # (B, 6x6x6, 3)
        return roi_grid_points

    def forward(self, batch_dict):
        """
        :param input_data: input dict
        :return:
        """

        targets_dict = self.proposal_layer(
            batch_dict, nms_config=self.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST']
        )
        if self.training:
            targets_dict = batch_dict.get('roi_targets_dict', None)
            if targets_dict is None:
                targets_dict = self.assign_targets(batch_dict)
                batch_dict['rois'] = targets_dict['rois']
                batch_dict['roi_labels'] = targets_dict['roi_labels']

        # RoI aware pooling
        if getattr(self.model_cfg, 'USE_GAUSSIAN_POOL', False):
            pooled_features = self._gaussian_roi_grid_pool(batch_dict)  # (BxN, 6x6x6, C)
        else:
            pooled_features = self.roi_grid_pool(batch_dict)  # (BxN, 6x6x6, C)

        grid_size = self.model_cfg.ROI_GRID_POOL.GRID_SIZE
        batch_size_rcnn = pooled_features.shape[0]
        pooled_features = pooled_features.permute(0, 2, 1).\
            contiguous().view(batch_size_rcnn, -1, grid_size, grid_size, grid_size)  # (BxN, C, 6, 6, 6)

        shared_features = self.shared_fc_layer(pooled_features.view(batch_size_rcnn, -1, 1))
        # 回归始终用 shared，保持几何分支与原先一致
        rcnn_reg = self.reg_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)  # (B, C)

        cls_features = None
        if self.task_decouple_align:
            x = shared_features
            cls_features = shared_features
            _cls_seq = self.cls_layers
            _n = len(_cls_seq)
            for i, layer in enumerate(_cls_seq):
                if i == _n - 1:
                    cls_features = x
                x = layer(x)
            rcnn_cls = x.transpose(1, 2).contiguous().squeeze(dim=1)
        else:
            rcnn_cls = self.cls_layers(shared_features).transpose(1, 2).contiguous().squeeze(dim=1)

        if not self.training:
            batch_cls_preds, batch_box_preds = self.generate_predicted_boxes(
                batch_size=batch_dict['batch_size'], rois=batch_dict['rois'], cls_preds=rcnn_cls, box_preds=rcnn_reg
            )
            batch_dict['batch_cls_preds'] = batch_cls_preds
            batch_dict['batch_box_preds'] = batch_box_preds
            batch_dict['cls_preds_normalized'] = False
        else:
            targets_dict['rcnn_cls'] = rcnn_cls
            targets_dict['rcnn_reg'] = rcnn_reg

            # 可选模块：跨密度对齐（ENABLED；ALIGN_TYPE=cosine|kl_logits）
            if self.prototype_align_loss_enabled:
                rois = targets_dict['rois']
                roi_labels = targets_dict['roi_labels']
                rois_flat = rois.reshape(-1, rois.shape[-1])
                lbl_flat = roi_labels.reshape(-1)
                # 任务解耦：基于特征的 cosine / asymmetric 用 cls 隐藏特征；kl 仍仅用 logits
                if self.task_decouple_align and cls_features is not None:
                    align_feat_2d = cls_features.squeeze(-1)
                else:
                    align_feat_2d = shared_features.squeeze(-1)
                if self.prototype_align_type == 'kl_logits':
                    loss_prototype = self.compute_class_balanced_logit_kl_alignment_loss(
                        cls_preds=rcnn_cls,
                        rois=rois_flat,
                        roi_labels=lbl_flat,
                        dense_azimuth_deg=self.prototype_dense_azimuth_deg,
                        min_samples=self.prototype_min_samples,
                        temperature=self.prototype_kl_temperature,
                    )
                elif self.prototype_align_type == 'asymmetric_projection':
                    loss_prototype = self.compute_projected_class_balanced_alignment_loss(
                        shared_features=align_feat_2d,
                        rois=rois_flat,
                        roi_labels=lbl_flat,
                        cls_preds=rcnn_cls,
                        dense_azimuth_deg=self.prototype_dense_azimuth_deg,
                        min_samples=self.prototype_min_samples,
                        class_weight_mode=self.asym_proj_class_weight_mode,
                        residual_projector=self.asym_proj_residual,
                    )
                else:
                    loss_prototype = self.compute_class_balanced_prototype_alignment_loss(
                        shared_features=align_feat_2d,
                        rois=rois_flat,
                        roi_labels=lbl_flat,
                        cls_preds=rcnn_cls,
                        dense_azimuth_deg=self.prototype_dense_azimuth_deg,
                        min_samples=self.prototype_min_samples,
                    )
                targets_dict['loss_prototype_align_raw'] = loss_prototype
                targets_dict['loss_prototype_align'] = loss_prototype * self.prototype_align_lambda

            self.forward_ret_dict = targets_dict

        return batch_dict

    def get_loss(self, tb_dict=None):
        rcnn_loss, tb_dict = super().get_loss(tb_dict)
        if self.prototype_align_loss_enabled and self.forward_ret_dict is not None \
                and 'loss_prototype_align' in self.forward_ret_dict:
            loss_align = self.forward_ret_dict['loss_prototype_align']
            loss_align_raw = self.forward_ret_dict.get('loss_prototype_align_raw', loss_align)
            rcnn_loss = rcnn_loss + loss_align
            tb_dict['rcnn_loss_prototype_align'] = loss_align.item()
            tb_dict['rcnn_loss_prototype_align_raw'] = loss_align_raw.item()
            tb_dict['rcnn_loss'] = rcnn_loss.item()

            if self.prototype_align_print_raw:
                self._prototype_align_print_counter += 1
                pe = self.prototype_align_print_every
                if pe <= 0 or (self._prototype_align_print_counter % pe == 0):
                    print(
                        '[PVRCNNHead] prototype_align (%s): raw=%.6f  LAMBDA=%.6f  weighted=%.6f'
                        % (self.prototype_align_type, loss_align_raw.item(), self.prototype_align_lambda, loss_align.item()),
                        flush=True,
                    )
        return rcnn_loss, tb_dict
