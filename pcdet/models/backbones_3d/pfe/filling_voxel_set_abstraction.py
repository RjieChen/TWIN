import torch

from ....ops.pointnet2.pointnet2_stack import pointnet2_utils as pointnet2_stack_utils
from ....utils import common_utils
from .voxel_set_abstraction import (
    VoxelSetAbstraction,
    allocate_fps_quotas,
    sample_points_with_roi,
)


def _adjust_fps_quotas_to_budget(quotas, point_counts, target_K):
    """将配额限制在点数内，并把总和调整到 target_K（在容量允许范围内）。"""
    quotas = torch.minimum(quotas, point_counts).long().clone()
    cur = int(quotas.sum().item())
    headroom = (point_counts - quotas).long()
    if cur < target_K:
        for _ in range(target_K - cur):
            if headroom.sum() == 0:
                break
            j = int(headroom.argmax().item())
            quotas[j] += 1
            headroom[j] -= 1
    elif cur > target_K:
        for _ in range(cur - target_K):
            mask = quotas > 0
            if not mask.any():
                break
            q = quotas.clone()
            q[~mask] = -1
            j = int(q.argmax().item())
            quotas[j] -= 1
    return quotas


def water_filling_proposal_fps(points, roi_boxes, num_sampled_points):
    """
    以每个 Proposal 为单元：按最近邻归属统计点数，注水分配 FPS 名额，再对各单元做 stack FPS。

    Args:
        points: (N, 3) 已通过 Proposal-centric 过滤的点
        roi_boxes: (M, 7 + C)
        num_sampled_points: int，本帧目标关键点总数 K

    Returns:
        sampled_points: (N_out, 3)，N_out 在点数不足时可能小于 K，由上层与 FPS 分支一致地做 repeat 填充
    """
    if roi_boxes.shape[0] == 0:
        if points.shape[0] == 0:
            return points.view(0, 3)
        cur_pt_idxs = pointnet2_stack_utils.farthest_point_sample(
            points.unsqueeze(0)[:, :, 0:3].contiguous(), num_sampled_points
        ).long()
        if points.shape[0] < num_sampled_points:
            times = int(num_sampled_points / points.shape[0]) + 1
            non_empty = cur_pt_idxs[0, : points.shape[0]]
            cur_pt_idxs[0] = non_empty.repeat(times)[:num_sampled_points]
        return points[cur_pt_idxs[0]]

    if points.shape[0] == 0:
        return points.view(0, 3)

    M = roi_boxes.shape[0]
    distance = (points[:, None, :] - roi_boxes[None, :, 0:3]).norm(dim=-1)
    nearest_roi = distance.argmin(dim=-1)

    point_counts = points.new_zeros(M, dtype=torch.long)
    ones = torch.ones_like(nearest_roi, dtype=torch.long)
    point_counts.scatter_add_(0, nearest_roi, ones)

    quotas = allocate_fps_quotas(point_counts, num_sampled_points)
    quotas = _adjust_fps_quotas_to_budget(quotas, point_counts, num_sampled_points)

    xyz_points_list = []
    xyz_batch_cnt = []
    num_sampled_points_list = []

    for i in range(M):
        c = int(point_counts[i].item())
        q = int(quotas[i].item())
        if c == 0 or q == 0:
            continue
        mask = nearest_roi == i
        xyz_points_list.append(points[mask])
        xyz_batch_cnt.append(c)
        num_sampled_points_list.append(min(q, c))

    if len(xyz_batch_cnt) == 0:
        cur_pt_idxs = pointnet2_stack_utils.farthest_point_sample(
            points.unsqueeze(0)[:, :, 0:3].contiguous(), num_sampled_points
        ).long()
        if points.shape[0] < num_sampled_points:
            times = int(num_sampled_points / points.shape[0]) + 1
            non_empty = cur_pt_idxs[0, : points.shape[0]]
            cur_pt_idxs[0] = non_empty.repeat(times)[:num_sampled_points]
        return points[cur_pt_idxs[0]]

    xyz = torch.cat(xyz_points_list, dim=0)
    xyz_batch_cnt_t = torch.tensor(xyz_batch_cnt, device=points.device, dtype=torch.int32)
    sampled_points_batch_cnt = torch.tensor(num_sampled_points_list, device=points.device, dtype=torch.int32)

    sampled_pt_idxs = pointnet2_stack_utils.stack_farthest_point_sample(
        xyz.contiguous(), xyz_batch_cnt_t, sampled_points_batch_cnt
    ).long()

    sampled_points = xyz[sampled_pt_idxs]
    return sampled_points


class FillingVoxelSetAbstraction(VoxelSetAbstraction):
    """
    PV-RCNN++ 风格 PFE，关键点阶段用「Proposal 为单元 + 注水 FPS 配额」替代扇区 FPS（SPC）。
    配置中设置 SAMPLE_METHOD: WF，并使用 WF_SAMPLING（可与 SPC 共用半径等字段）。
    """

    def water_filling_proposal_centric_sampling(self, roi_boxes, points):
        wf_cfg = self.model_cfg.get('WF_SAMPLING', self.model_cfg.get('SPC_SAMPLING', None))
        if wf_cfg is None:
            raise ValueError('FillingVoxelSetAbstraction 需要配置 WF_SAMPLING 或 SPC_SAMPLING')

        sampled_points, _ = sample_points_with_roi(
            rois=roi_boxes,
            points=points,
            sample_radius_with_roi=wf_cfg.SAMPLE_RADIUS_WITH_ROI,
            num_max_points_of_part=wf_cfg.get('NUM_POINTS_OF_EACH_SAMPLE_PART', 200000),
        )
        return water_filling_proposal_fps(
            points=sampled_points,
            roi_boxes=roi_boxes,
            num_sampled_points=self.model_cfg.NUM_KEYPOINTS,
        )

    def get_sampled_points(self, batch_dict):
        batch_size = batch_dict['batch_size']
        if self.model_cfg.POINT_SOURCE == 'raw_points':
            src_points = batch_dict['points'][:, 1:4]
            batch_indices = batch_dict['points'][:, 0].long()
        elif self.model_cfg.POINT_SOURCE == 'voxel_centers':
            src_points = common_utils.get_voxel_centers(
                batch_dict['voxel_coords'][:, 1:4],
                downsample_times=1,
                voxel_size=self.voxel_size,
                point_cloud_range=self.point_cloud_range,
            )
            batch_indices = batch_dict['voxel_coords'][:, 0].long()
        else:
            raise NotImplementedError

        keypoints_list = []
        for bs_idx in range(batch_size):
            bs_mask = batch_indices == bs_idx
            sampled_points = src_points[bs_mask].unsqueeze(dim=0)

            if self.model_cfg.SAMPLE_METHOD == 'FPS':
                cur_pt_idxs = pointnet2_stack_utils.farthest_point_sample(
                    sampled_points[:, :, 0:3].contiguous(), self.model_cfg.NUM_KEYPOINTS
                ).long()

                if sampled_points.shape[1] < self.model_cfg.NUM_KEYPOINTS:
                    times = int(self.model_cfg.NUM_KEYPOINTS / sampled_points.shape[1]) + 1
                    non_empty = cur_pt_idxs[0, : sampled_points.shape[1]]
                    cur_pt_idxs[0] = non_empty.repeat(times)[: self.model_cfg.NUM_KEYPOINTS]

                keypoints = sampled_points[0][cur_pt_idxs[0]].unsqueeze(dim=0)

            elif self.model_cfg.SAMPLE_METHOD == 'SPC':
                cur_keypoints = self.sectorized_proposal_centric_sampling(
                    roi_boxes=batch_dict['rois'][bs_idx], points=sampled_points[0]
                )
                bs_idxs = cur_keypoints.new_ones(cur_keypoints.shape[0]) * bs_idx
                keypoints = torch.cat((bs_idxs[:, None], cur_keypoints), dim=1)

            elif self.model_cfg.SAMPLE_METHOD == 'WF':
                cur_keypoints = self.water_filling_proposal_centric_sampling(
                    roi_boxes=batch_dict['rois'][bs_idx], points=sampled_points[0]
                )
                if cur_keypoints.shape[0] < self.model_cfg.NUM_KEYPOINTS and cur_keypoints.shape[0] > 0:
                    times = int(self.model_cfg.NUM_KEYPOINTS / cur_keypoints.shape[0]) + 1
                    rep = cur_keypoints.repeat(times, 1)[: self.model_cfg.NUM_KEYPOINTS]
                    cur_keypoints = rep
                elif cur_keypoints.shape[0] == 0 and sampled_points.shape[1] > 0:
                    cur_pt_idxs = pointnet2_stack_utils.farthest_point_sample(
                        sampled_points[:, :, 0:3].contiguous(), self.model_cfg.NUM_KEYPOINTS
                    ).long()
                    if sampled_points.shape[1] < self.model_cfg.NUM_KEYPOINTS:
                        t2 = int(self.model_cfg.NUM_KEYPOINTS / sampled_points.shape[1]) + 1
                        ne = cur_pt_idxs[0, : sampled_points.shape[1]]
                        cur_pt_idxs[0] = ne.repeat(t2)[: self.model_cfg.NUM_KEYPOINTS]
                    cur_keypoints = sampled_points[0][cur_pt_idxs[0]]

                bs_idxs = cur_keypoints.new_ones(cur_keypoints.shape[0]) * bs_idx
                keypoints = torch.cat((bs_idxs[:, None], cur_keypoints), dim=1)
            else:
                raise NotImplementedError

            keypoints_list.append(keypoints)

        keypoints = torch.cat(keypoints_list, dim=0)
        if len(keypoints.shape) == 3:
            batch_idx = (
                torch.arange(batch_size, device=keypoints.device).view(-1, 1).repeat(1, keypoints.shape[1]).view(-1, 1)
            )
            keypoints = torch.cat((batch_idx.float(), keypoints.view(-1, 3)), dim=1)

        return keypoints
