from multiview_stitcher.fusion._core import (
    BoundingBox,
    FusionReducer,
    calc_fusion_stack_properties,
    calc_output_resolution_factors,
    calc_stack_properties_from_view_properties_and_params,
    calc_stack_properties_from_volume,
    first_view_fusion,
    fuse,
    get_downscaled_stack_properties,
    max_fusion,
    prepare_block_fusion,
    process_output_chunksize,
    process_output_stack_properties,
    simple_average_fusion,
    weighted_average_fusion,
)
from multiview_stitcher.fusion.mv_deconv import multi_view_deconvolution
from multiview_stitcher.misc_utils import (
    BackendFallbackWarning,
    supports_backend_arrays,
)

__all__ = [
    # high level API
    "fuse",

    "calc_fusion_stack_properties",
    "calc_output_resolution_factors",
    "get_downscaled_stack_properties",
    "calc_stack_properties_from_view_properties_and_params",
    "calc_stack_properties_from_volume",
    "prepare_block_fusion",
    "process_output_chunksize",
    "process_output_stack_properties",

    # fusion methods
    "FusionReducer",
    "simple_average_fusion",
    "weighted_average_fusion",
    "max_fusion",
    "first_view_fusion",
    "multi_view_deconvolution",

    # custom functions on a compute backend
    "supports_backend_arrays",
    "BackendFallbackWarning",
]
