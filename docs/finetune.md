# finetune module

Fine-tune SAM 1 (`SamGeo`), SAM 2 (`SamGeo2`), and SAM 3 (`SamGeo3`,
Transformers backend) models on custom geospatial imagery and annotations
(GeoTIFF masks or vector layers such as GeoJSON, GeoPackage, and Shapefile),
with optional TorchGeo spatial sampling and mergeable LoRA adapters.

See the interactive [Fine-tuning Example Notebook](examples/finetune.md) for a
step-by-step walkthrough.

## Quick start

### 1. Tile a large GeoTIFF + vector/raster labels and fine-tune SAM 1

```python
from samgeo import (
    GeoSAMDataset,
    SamGeo,
    SamGeoFinetuner,
    prepare_training_tiles,
    split_dataset_paths,
)

tiles = prepare_training_tiles(
    image_path="orthomosaic.tif",
    label_path="buildings.geojson",  # or "buildings_mask.tif"
    output_dir="./training_tiles",
    tile_size=512,
    overlap=64,
    min_foreground_ratio=0.01,
)

tr_imgs, tr_msks, va_imgs, va_msks = split_dataset_paths(
    tiles["image_paths"], tiles["mask_paths"], val_ratio=0.2
)

train_ds = GeoSAMDataset(tr_imgs, tr_msks, prompt_type="box", augment=True)
val_ds = GeoSAMDataset(va_imgs, va_msks, prompt_type="box", bbox_shift=0)

finetuner = SamGeoFinetuner(
    model_version="sam",
    model_type="vit_b",
    use_lora=True,
    lora_rank=4,
)
history = finetuner.train(
    train_dataset=train_ds,
    val_dataset=val_ds,
    output_dir="./checkpoints",
    epochs=20,
    batch_size=4,
    lr=1e-4,
)

# Load the fine-tuned checkpoint directly into SamGeo
sam = SamGeo(
    model_type="vit_b",
    checkpoint=history["best_checkpoint"],
    automatic=False,
)
```

### 2. Sample directly from large rasters with TorchGeo

```python
from samgeo import SamGeo2, SamGeoFinetuner, TorchGeoSAMDataset

train_ds = TorchGeoSAMDataset(
    image_paths="./rasters",
    mask_paths="./masks",
    patch_size=512,
    length=200,
    sampler_type="random",
    prompt_type="both",
    augment=True,
)

finetuner = SamGeoFinetuner(
    model_version="sam2",
    model_type="sam2-hiera-tiny",
    use_lora=True,
)
history = finetuner.train(
    train_dataset=train_ds,
    output_dir="./sam2_checkpoints",
    epochs=15,
    batch_size=4,
)

sam2 = SamGeo2(
    model_id="sam2-hiera-tiny",
    checkpoint=history["best_checkpoint"],
    automatic=False,
)
```

### 3. Fine-tune SAM 3 (`SamGeo3`, Transformers backend) with text prompts

```python
from samgeo import GeoSAMDataset, SamGeo3, SamGeoFinetuner

train_ds = GeoSAMDataset(
    images_dir="./training_tiles/images",
    masks_dir="./training_tiles/masks",
    text_prompt="building",
    return_all_instances=True,
    augment=True,
)

finetuner = SamGeoFinetuner(
    model_version="sam3",
    model_type="facebook/sam3",
    text_prompt="building",
    use_lora=True,
    lora_rank=4,
)
history = finetuner.train(
    train_dataset=train_ds,
    output_dir="./sam3_checkpoints",
    epochs=10,
    batch_size=2,
    lr=1e-4,
)

# Load the fine-tuned Hugging Face checkpoint directory directly into SamGeo3
sam3 = SamGeo3(
    backend="transformers",
    model_id=history["best_checkpoint"],
)
sam3.set_image("orthomosaic.tif")
sam3.generate_masks("building")
```

::: samgeo.finetune
