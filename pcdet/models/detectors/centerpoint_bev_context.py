from .centerpoint import CenterPoint
from ..model_utils.bev_window_attention import BEVWindowAttention


class CenterPointBEVContext(CenterPoint):
    def __init__(self, model_cfg, num_class, dataset):
        super().__init__(model_cfg=model_cfg, num_class=num_class, dataset=dataset)
        self.bev_context = None
        if model_cfg.get('BEV_CONTEXT', None) is not None:
            self.bev_context = BEVWindowAttention(
                model_cfg=model_cfg.BEV_CONTEXT,
                input_channels=self.backbone_2d.num_bev_features,
            )

    def forward(self, batch_dict):
        for cur_module in self.module_list:
            batch_dict = cur_module(batch_dict)
            if cur_module is self.backbone_2d and self.bev_context is not None:
                batch_dict = self.bev_context(batch_dict)

        if self.training:
            loss, tb_dict, disp_dict = self.get_training_loss()
            ret_dict = {
                'loss': loss
            }
            return ret_dict, tb_dict, disp_dict

        pred_dicts, recall_dicts = self.post_processing(batch_dict)
        return pred_dicts, recall_dicts

    def get_training_loss(self):
        loss, tb_dict, disp_dict = super().get_training_loss()
        if self.bev_context is not None:
            tb_dict.update(self.bev_context.get_stats())
        return loss, tb_dict, disp_dict
