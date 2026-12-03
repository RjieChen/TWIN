"""
PV-RCNN 变体：在 PFE 之前执行 RPN 与 proposal_layer，使 batch_dict['rois'] 在关键点采样前可用。

用于 PFE 的 SAMPLE_METHOD 为 WF（注水 FPS）或 SPC（扇区 FPS）等依赖 Proposal 的策略。
标准 MODEL.NAME: PVRCNN 的 module 顺序下 PFE 早于 dense_head，无法提供 rois；本类不改变 PVRCNN 默认行为。
"""
from .pv_rcnn import PVRCNN


class PVRCNNProposalFirst(PVRCNN):
    def forward(self, batch_dict):
        batch_dict = self.vfe(batch_dict)
        batch_dict = self.backbone_3d(batch_dict)
        batch_dict = self.map_to_bev_module(batch_dict)
        batch_dict = self.backbone_2d(batch_dict)
        batch_dict = self.dense_head(batch_dict)

        batch_dict = self.roi_head.proposal_layer(
            batch_dict,
            nms_config=self.roi_head.model_cfg.NMS_CONFIG['TRAIN' if self.training else 'TEST'],
        )
        if self.training:
            targets_dict = self.roi_head.assign_targets(batch_dict)
            batch_dict['rois'] = targets_dict['rois']
            batch_dict['roi_labels'] = targets_dict['roi_labels']
            batch_dict['roi_targets_dict'] = targets_dict

        batch_dict = self.pfe(batch_dict)
        if self.point_head is not None:
            batch_dict = self.point_head(batch_dict)
        batch_dict = self.roi_head(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            ret_dict = {'loss': loss}
            return ret_dict, tb_dict, disp_dict
        pred_dicts, recall_dicts = self.post_processing(batch_dict)
        return pred_dicts, recall_dicts

