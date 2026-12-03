from .detector3d_template import Detector3DTemplate
from .PartA2_net import PartA2Net
from .point_rcnn import PointRCNN
from .pointpillar import PointPillar
from .pv_rcnn import PVRCNN
from .pv_rcnn_proposal_first import PVRCNNProposalFirst
from .second_net import SECONDNet
from .second_net_iou import SECONDNetIoU
from .caddn import CaDDN
from .voxel_rcnn import VoxelRCNN
from .centerpoint import CenterPoint
from .centerpoint_bev_context import CenterPointBEVContext
from .pv_rcnn_plusplus import PVRCNNPlusPlus
from .mppnet import MPPNet
from .mppnet_e2e import MPPNetE2E
from .pillarnet import PillarNet
from .voxelnext import VoxelNeXt
from .transfusion import TransFusion
from .bevfusion import BevFusion
from .centerpoint_dsvt_kd import CenterPointDSVTKD
from .hmds_net import HMDSNet
from .hmds_net_late_fusion import HMDSNetLateFusion
from .dual_detector import DualDetector
from .cnn_trans_fusion_detector import CnnTransFusionDetector
from .frozen_source_cnn_trans_fusion_detector import FrozenSourceCnnTransFusionDetector
from .prior_cnn_fusion_detector import PriorCnnFusionDetector

__all__ = {
    'Detector3DTemplate': Detector3DTemplate,
    'SECONDNet': SECONDNet,
    'PartA2Net': PartA2Net,
    'PVRCNN': PVRCNN,
    'PVRCNNProposalFirst': PVRCNNProposalFirst,
    'PointPillar': PointPillar,
    'PointRCNN': PointRCNN,
    'SECONDNetIoU': SECONDNetIoU,
    'CaDDN': CaDDN,
    'VoxelRCNN': VoxelRCNN,
    'CenterPoint': CenterPoint,
    'CenterPointBEVContext': CenterPointBEVContext,
    'CenterPointDSVTKD': CenterPointDSVTKD,
    'HMDSNet': HMDSNet,
    'HMDSNetLateFusion': HMDSNetLateFusion,
    'DualDetector': DualDetector,
    'CnnTransFusionDetector': CnnTransFusionDetector,
    'FrozenSourceCnnTransFusionDetector': FrozenSourceCnnTransFusionDetector,
    'PriorCnnFusionDetector': PriorCnnFusionDetector,
    'PillarNet': PillarNet,
    'PVRCNNPlusPlus': PVRCNNPlusPlus,
    'MPPNet': MPPNet,
    'MPPNetE2E': MPPNetE2E,
    'PillarNet': PillarNet,
    'VoxelNeXt': VoxelNeXt,
    'TransFusion': TransFusion,
    'BevFusion': BevFusion,
}


def build_detector(model_cfg, num_class, dataset):
    model = __all__[model_cfg.NAME](
        model_cfg=model_cfg, num_class=num_class, dataset=dataset
    )

    return model
