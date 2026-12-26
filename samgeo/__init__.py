"""Top-level package for segment-geospatial."""

__author__ = """Qiusheng Wu"""
__email__ = "giswqs@gmail.com"
__version__ = "1.6.0"


from .samgeo import *  # noqa: F403
from .samgeo2 import *  # noqa: F403
from .samgeo3 import *  # noqa: F403
from .finetune import (
    DiceLoss,
    FocalLoss,
    GeoSAMDataset,
    LoRALinear,
    SAMLoss,
    SamGeoFinetuner,
    TorchGeoSAMDataset,
    compute_segmentation_metrics,
    finetune_sam,
    inject_lora,
    merge_lora,
    prepare_training_tiles,
    split_dataset_paths,
)

# Optional detectree2 support for tree crown delineation
try:
    from .detectree2 import (
        TreeCrownDelineator,
        tile_orthomosaic,
        prepare_training_data,
        stitch_predictions,
        list_pretrained_models,
        download_sample_data,
    )
except ImportError:
    pass  # detectree2 not installed
