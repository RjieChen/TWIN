from .bev_late_fusion import BevLateConcatFusion
from .bev_multiscale_fusion import BevMultiScaleConcatFusion
from .bev_multiscale_level_fusion import BevMultiScaleLevelGateFusion
from .bev_multiscale_spatial_fusion import BevMultiScaleSpatialGateFusion
from .bev_multiscale_explicit_cnn_gate_fusion import (
    BevMultiScaleExplicitCnnGateFusion,
    BevMultiScaleImplicitCnnGateFusion,
    BevMultiScaleCnnLevelSpatialGateFusion,
)
from .bev_multiscale_fusion_se import BevMultiScaleSEFusion
from .bev_multiscale_residual_gate_fusion import (
    BevMultiScaleResidualGateFusion,
    ImplicitBevMultiScaleResidualGateFusion,
    ExplicitResidualCompatibilityGateFusion,
)
from .bev_aligned_residual_gate_fusion import BevAlignedResidualGateFusion
from .bev_class_specific_fusion import BevClassSpecificFusion

__all__ = {
    'BEV_LATE': BevLateConcatFusion,
    'BEV_MULTI_SCALE': BevMultiScaleConcatFusion,
    'BEV_MULTI_SCALE_LEVEL_GATE': BevMultiScaleLevelGateFusion,
    'BEV_MULTI_SCALE_SPATIAL_GATE': BevMultiScaleSpatialGateFusion,
    'BEV_MULTI_SCALE_EXPLICIT_CNN_GATE': BevMultiScaleExplicitCnnGateFusion,
    'BEV_MULTI_SCALE_IMPLICIT_CNN_GATE': BevMultiScaleImplicitCnnGateFusion,
    'BEV_MULTI_SCALE_CNN_LEVEL_SPATIAL_GATE': BevMultiScaleCnnLevelSpatialGateFusion,
    'BEV_MULTI_SCALE_SE': BevMultiScaleSEFusion,
    'BEV_MULTI_SCALE_RESIDUAL_GATE': BevMultiScaleResidualGateFusion,
    'BEV_MULTI_SCALE_IMPLICIT_RESIDUAL_GATE': ImplicitBevMultiScaleResidualGateFusion,
    'BEV_MULTI_SCALE_EXPLICIT_RESIDUAL_COMPATIBILITY': ExplicitResidualCompatibilityGateFusion,
    'BEV_ALIGNED_RESIDUAL_GATE': BevAlignedResidualGateFusion,
    'BEV_CLASS_SPECIFIC': BevClassSpecificFusion,
}
