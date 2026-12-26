"""Tests for samgeo.finetune module."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import geopandas as gpd
import numpy as np
import pytest
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.transform import from_origin
from shapely.geometry import box

from samgeo import finetune
from samgeo.finetune import (
    DiceLoss,
    FocalLoss,
    GeoSAMDataset,
    LoRALinear,
    SamGeoFinetuner,
    SAMLoss,
    TorchGeoSAMDataset,
    compute_segmentation_metrics,
    extract_prompts_from_mask,
    get_merged_state_dict,
    inject_lora,
    merge_lora,
    prepare_training_tiles,
    split_dataset_paths,
)

# ---------------------------------------------------------------------------
# Lightweight SAM 1 & SAM 2 stand-in models with exact component contracts
# ---------------------------------------------------------------------------


class _TinyAttention(nn.Module):
    def __init__(self, dim: int = 16) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, HW, C)
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        out = self.proj(v + 0.1 * (q * k))
        return out.transpose(1, 2).reshape(b, c, h, w)


class _TinyImageEncoder(nn.Module):
    def __init__(self, img_size: int = 64, embed_dim: int = 16) -> None:
        super().__init__()
        self.img_size = img_size
        self.stem = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)
        self.attn = _TinyAttention(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = F.gelu(self.stem(x))
        return feat + self.attn(feat)


class _TinyPromptEncoder(nn.Module):
    def __init__(self, embed_dim: int = 16, feat_size: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.feat_size = feat_size
        self.point_embed = nn.Linear(3, embed_dim)
        self.box_embed = nn.Linear(4, embed_dim)
        self.no_mask_embed = nn.Parameter(torch.zeros(1, embed_dim, 1, 1))
        self.pe = nn.Parameter(torch.zeros(1, embed_dim, feat_size, feat_size))

    def get_dense_pe(self) -> torch.Tensor:
        return self.pe

    def forward(
        self,
        points: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        boxes: Optional[torch.Tensor] = None,
        masks: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        device = self.pe.device
        sparse_parts: List[torch.Tensor] = []
        bs = 1

        if points is not None:
            coords, labels = points
            bs = coords.shape[0]
            pts = torch.cat([coords / 64.0, labels.float().unsqueeze(-1)], dim=-1)
            sparse_parts.append(self.point_embed(pts))

        if boxes is not None:
            bs = boxes.shape[0]
            sparse_parts.append(self.box_embed(boxes / 64.0).unsqueeze(1))

        if sparse_parts:
            sparse = torch.cat(sparse_parts, dim=1)
        else:
            sparse = torch.zeros((bs, 1, self.embed_dim), device=device)

        dense = self.no_mask_embed.expand(
            bs, self.embed_dim, self.feat_size, self.feat_size
        )
        return sparse, dense


class _TinyMaskDecoder(nn.Module):
    def __init__(self, embed_dim: int = 16, out_size: int = 32) -> None:
        super().__init__()
        self.out_size = out_size
        self.conv1 = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.head_single = nn.Conv2d(embed_dim, 1, kernel_size=1)
        self.head_multi = nn.Conv2d(embed_dim, 3, kernel_size=1)
        self.iou_single = nn.Linear(embed_dim, 1)
        self.iou_multi = nn.Linear(embed_dim, 3)

    def forward(
        self,
        image_embeddings: torch.Tensor,
        image_pe: torch.Tensor,
        sparse_prompt_embeddings: torch.Tensor,
        dense_prompt_embeddings: torch.Tensor,
        multimask_output: bool = False,
        repeat_image: bool = False,
        high_res_features: Optional[List[torch.Tensor]] = None,
    ):
        bs = sparse_prompt_embeddings.shape[0]
        img_emb = (
            image_embeddings.expand(bs, -1, -1, -1)
            if repeat_image
            else image_embeddings
        )
        prompt_bias = sparse_prompt_embeddings.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
        x = F.relu(
            self.conv1(img_emb + image_pe + dense_prompt_embeddings + prompt_bias)
        )
        if high_res_features:
            hr = F.interpolate(
                high_res_features[0],
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            x = x + hr
        pooled = x.mean(dim=(-2, -1))
        up = F.interpolate(
            x, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False
        )
        if multimask_output:
            masks = self.head_multi(up)
            ious = torch.sigmoid(self.iou_multi(pooled))
        else:
            masks = self.head_single(up)
            ious = torch.sigmoid(self.iou_single(pooled))
        return masks, ious


class _TinySam1(nn.Module):
    """Minimal SAM 1 model matching segment_anything.modeling.Sam interface."""

    def __init__(self, img_size: int = 64, embed_dim: int = 16) -> None:
        super().__init__()
        self.register_buffer(
            "pixel_mean", torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
        )
        self.register_buffer(
            "pixel_std", torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)
        )
        self.image_encoder = _TinyImageEncoder(img_size=img_size, embed_dim=embed_dim)
        self.prompt_encoder = _TinyPromptEncoder(
            embed_dim=embed_dim, feat_size=img_size // 4
        )
        self.mask_decoder = _TinyMaskDecoder(
            embed_dim=embed_dim, out_size=img_size // 2
        )

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        x = (x - self.pixel_mean) / self.pixel_std
        h, w = x.shape[-2:]
        padh = self.image_encoder.img_size - h
        padw = self.image_encoder.img_size - w
        return F.pad(x, (0, padw, 0, padh))

    def postprocess_masks(
        self,
        masks: torch.Tensor,
        input_size: Tuple[int, int],
        original_size: Tuple[int, int],
    ) -> torch.Tensor:
        masks = F.interpolate(
            masks,
            (self.image_encoder.img_size, self.image_encoder.img_size),
            mode="bilinear",
            align_corners=False,
        )
        masks = masks[..., : input_size[0], : input_size[1]]
        return F.interpolate(masks, original_size, mode="bilinear", align_corners=False)


class _TinySam2MaskDecoder(_TinyMaskDecoder):
    """SAM 2 mask decoder returns a 4-tuple."""

    def forward(self, *args: Any, **kwargs: Any):
        masks, ious = super().forward(*args, **kwargs)
        return masks, ious, None, None


class _TinySam2(nn.Module):
    """Minimal SAM 2 model matching sam2.modeling.sam2_base.SAM2Base interface."""

    def __init__(self, image_size: int = 64, embed_dim: int = 16) -> None:
        super().__init__()
        self.image_size = image_size
        self.directly_add_no_mem_embed = True
        self.no_mem_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.image_encoder = _TinyImageEncoder(img_size=image_size, embed_dim=embed_dim)
        self.sam_prompt_encoder = _TinyPromptEncoder(
            embed_dim=embed_dim, feat_size=image_size // 4
        )
        self.sam_mask_decoder = _TinySam2MaskDecoder(
            embed_dim=embed_dim, out_size=image_size // 2
        )

    def forward_image(self, img_batch: torch.Tensor) -> Dict[str, Any]:
        low = self.image_encoder(img_batch)
        high = F.interpolate(low, scale_factor=2, mode="bilinear", align_corners=False)
        return {
            "backbone_fpn": [high, low],
            "vision_pos_enc": [torch.zeros_like(high), torch.zeros_like(low)],
        }

    def _prepare_backbone_features(self, backbone_out: Dict[str, Any]):
        feature_maps = backbone_out["backbone_fpn"]
        pos_enc = backbone_out["vision_pos_enc"]
        feat_sizes = [(x.shape[-2], x.shape[-1]) for x in pos_enc]
        vision_feats = [x.flatten(2).permute(2, 0, 1) for x in feature_maps]
        vision_pos = [x.flatten(2).permute(2, 0, 1) for x in pos_enc]
        return backbone_out, vision_feats, vision_pos, feat_sizes


# ---------------------------------------------------------------------------
# Helpers to create synthetic geospatial rasters & vectors
# ---------------------------------------------------------------------------


def _write_synthetic_geotiff_and_labels(
    tmp_path: Path,
    height: int = 128,
    width: int = 128,
    bands: int = 3,
    crs: str = "EPSG:32611",
) -> Tuple[Path, Path, Path]:
    """Create a synthetic GeoTIFF, matching raster mask, and EPSG:4326 GeoJSON."""
    transform = from_origin(500000.0, 4000000.0, 1.0, 1.0)
    rng = np.random.default_rng(0)

    # Create distinguishable foreground squares so a tiny model can actually learn
    img = rng.integers(10, 60, size=(bands, height, width), dtype=np.uint8)
    mask = np.zeros((height, width), dtype=np.uint8)

    squares = [
        (16, 48, 16, 48),
        (72, 112, 16, 56),
        (20, 56, 76, 116),
        (76, 112, 76, 112),
    ]
    geoms = []
    for idx, (r0, r1, c0, c1) in enumerate(squares, start=1):
        img[:, r0:r1, c0:c1] = rng.integers(
            190, 250, size=(bands, r1 - r0, c1 - c0), dtype=np.uint8
        )
        mask[r0:r1, c0:c1] = idx
        minx = 500000.0 + c0
        maxx = 500000.0 + c1
        maxy = 4000000.0 - r0
        miny = 4000000.0 - r1
        geoms.append(box(minx, miny, maxx, maxy))

    img_path = tmp_path / "scene.tif"
    msk_path = tmp_path / "mask.tif"
    vec_path = tmp_path / "labels.geojson"

    with rasterio.open(
        img_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=bands,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(img)

    with rasterio.open(
        msk_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype="uint8",
        crs=crs,
        transform=transform,
    ) as dst:
        dst.write(mask, 1)

    gdf = gpd.GeoDataFrame(
        {"class_id": [10, 20, 30, 40]},
        geometry=geoms,
        crs=crs,
    ).to_crs("EPSG:4326")
    gdf.to_file(vec_path, driver="GeoJSON")

    return img_path, msk_path, vec_path


# ---------------------------------------------------------------------------
# Data preparation & dataset tests
# ---------------------------------------------------------------------------


def test_prepare_training_tiles_from_raster_mask(tmp_path):
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path, bands=4)
    out_dir = tmp_path / "tiles_raster"

    summary = prepare_training_tiles(
        image_path=img_path,
        label_path=msk_path,
        output_dir=out_dir,
        tile_size=64,
        overlap=0,
        bands=[1, 2, 3],
        min_foreground_ratio=0.01,
    )

    assert summary["num_tiles"] == 4
    assert len(summary["image_paths"]) == 4
    assert len(summary["mask_paths"]) == 4

    with rasterio.open(summary["image_paths"][0]) as src:
        assert src.shape == (64, 64)
        assert src.count == 3
        assert src.crs.to_string() == "EPSG:32611"


def test_prepare_training_tiles_from_reprojected_vector(tmp_path):
    img_path, _, vec_path = _write_synthetic_geotiff_and_labels(tmp_path)
    out_dir = tmp_path / "tiles_vector"

    summary = prepare_training_tiles(
        image_path=img_path,
        label_path=vec_path,
        output_dir=out_dir,
        tile_size=64,
        binary=False,
        class_column="class_id",
        min_foreground_ratio=0.01,
    )

    assert summary["num_tiles"] == 4
    burned_values = set()
    for p in summary["mask_paths"]:
        with rasterio.open(p) as src:
            burned_values.update(np.unique(src.read(1)).tolist())
    assert {10, 20, 30, 40}.issubset(burned_values)


def test_prepare_training_tiles_validation_errors(tmp_path):
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    with pytest.raises(FileNotFoundError):
        prepare_training_tiles(tmp_path / "missing.tif", msk_path, tmp_path / "out")
    with pytest.raises(ValueError, match="overlap"):
        prepare_training_tiles(
            img_path, msk_path, tmp_path / "out", tile_size=64, overlap=64
        )


def test_split_dataset_paths_reproducible():
    imgs = [f"img_{i}.tif" for i in range(10)]
    msks = [f"msk_{i}.tif" for i in range(10)]
    tr_i1, tr_m1, va_i1, va_m1 = split_dataset_paths(imgs, msks, val_ratio=0.2, seed=7)
    tr_i2, tr_m2, va_i2, va_m2 = split_dataset_paths(imgs, msks, val_ratio=0.2, seed=7)

    assert tr_i1 == tr_i2
    assert va_i1 == va_i2
    assert len(tr_i1) == 8 and len(va_i1) == 2
    assert set(tr_i1).isdisjoint(set(va_i1))
    assert [Path(p).stem.replace("img", "msk") for p in tr_i1] == [
        Path(p).stem for p in tr_m1
    ]


def test_extract_prompts_all_modes_and_empty_mask():
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:30, 15:40] = 1
    mask[40:55, 40:55] = 2

    rng = np.random.default_rng(123)
    bin_mask, prompts = extract_prompts_from_mask(
        mask, prompt_type="box", bbox_shift=0, instance_mode="union", rng=rng
    )
    assert bin_mask.shape == (64, 64)
    assert prompts["boxes"].tolist() == [15.0, 10.0, 54.0, 54.0]

    # Instance mode picks exactly one object
    bin_inst, inst_prompts = extract_prompts_from_mask(
        mask,
        prompt_type="both",
        bbox_shift=3,
        num_pos_points=2,
        num_neg_points=1,
        instance_mode="random",
        rng=rng,
    )
    assert inst_prompts["boxes"].shape == (4,)
    assert inst_prompts["point_coords"].shape == (3, 2)
    assert inst_prompts["point_labels"].tolist() == [1, 1, 0]
    assert bin_inst.sum() in (20 * 25, 15 * 15)

    # Prompt-free mode
    _, none_prompts = extract_prompts_from_mask(mask, prompt_type="none")
    assert none_prompts == {}

    # Empty mask should never crash
    empty = np.zeros((32, 32), dtype=np.uint8)
    bin_empty, empty_prompts = extract_prompts_from_mask(
        empty, prompt_type="both", num_pos_points=2, num_neg_points=1, rng=rng
    )
    assert bin_empty.sum() == 0
    assert empty_prompts["boxes"].tolist() == [0.0, 0.0, 31.0, 31.0]
    assert (empty_prompts["point_labels"] == 0).all()


def test_geosam_dataset_loading_and_augmentation(tmp_path):
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=64
    )

    ds = GeoSAMDataset(
        images_dir=summary["images_dir"],
        masks_dir=summary["masks_dir"],
        prompt_type="both",
        num_pos_points=2,
        num_neg_points=1,
        augment=True,
        target_size=48,
        seed=42,
    )
    assert len(ds) == 4
    sample = ds[0]
    assert sample["image"].shape == (3, 48, 48)
    assert sample["mask"].shape == (1, 48, 48)
    assert sample["boxes"].shape == (4,)
    assert sample["point_coords"].shape == (3, 2)
    assert sample["original_size"] == (48, 48)


def test_torchgeo_sam_dataset_raster_and_vector(tmp_path):
    pytest.importorskip("torchgeo")

    img_dir = tmp_path / "tg_img"
    msk_dir = tmp_path / "tg_msk"
    vec_dir = tmp_path / "tg_vec"
    img_dir.mkdir()
    msk_dir.mkdir()
    vec_dir.mkdir()

    transform = from_origin(500000.0, 4000000.0, 1.0, 1.0)
    img = np.random.default_rng(1).integers(0, 255, (3, 128, 128), dtype=np.uint8)
    msk = np.zeros((1, 128, 128), dtype=np.uint8)
    msk[0, 20:100, 20:100] = 1

    with rasterio.open(
        img_dir / "tile.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(img)

    with rasterio.open(
        msk_dir / "tile.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(msk)

    gdf = gpd.GeoDataFrame(
        {"class": [1]},
        geometry=[box(500010, 3999880, 500110, 3999990)],
        crs="EPSG:32611",
    )
    gdf.to_file(vec_dir / "tile.geojson", driver="GeoJSON")

    # Random sampler with raster masks
    ds_random = TorchGeoSAMDataset(
        image_paths=str(img_dir),
        mask_paths=str(msk_dir),
        patch_size=64,
        length=4,
        sampler_type="random",
        prompt_type="box",
        skip_empty=True,
        seed=42,
    )
    assert len(ds_random) == 4
    sample = ds_random[0]
    assert sample["image"].shape == (3, 64, 64)
    assert sample["mask"].shape == (1, 64, 64)
    assert sample["mask"].sum() > 0
    assert sample["boxes"].shape == (4,)

    # Grid sampler with vector labels
    ds_grid = TorchGeoSAMDataset(
        image_paths=str(img_dir),
        vector_paths=str(vec_dir),
        patch_size=64,
        stride=64,
        sampler_type="grid",
        prompt_type="point",
        seed=42,
    )
    assert len(ds_grid) >= 1
    sample_v = ds_grid[0]
    assert sample_v["image"].shape == (3, 64, 64)
    assert sample_v["point_coords"].shape == (1, 2)


# ---------------------------------------------------------------------------
# Losses, metrics, and LoRA tests
# ---------------------------------------------------------------------------


def test_losses_and_metrics():
    targets = torch.zeros((2, 1, 16, 16))
    targets[:, :, 4:12, 4:12] = 1.0

    perfect_logits = torch.where(targets > 0.5, torch.tensor(10.0), torch.tensor(-10.0))
    bad_logits = -perfect_logits

    dice = DiceLoss()
    focal = FocalLoss()
    sam_loss = SAMLoss(
        focal_weight=20.0, dice_weight=1.0, bce_weight=0.5, iou_weight=1.0
    )

    assert dice(perfect_logits, targets) < 0.01
    assert focal(perfect_logits, targets) < 0.01
    assert sam_loss(perfect_logits, targets, iou_predictions=torch.ones((2, 1))) < 0.05
    assert sam_loss(bad_logits, targets, iou_predictions=torch.ones((2, 1))) > 5.0

    m_perfect = compute_segmentation_metrics(perfect_logits, targets)
    assert m_perfect["iou"] == pytest.approx(1.0, abs=1e-5)
    assert m_perfect["dice"] == pytest.approx(1.0, abs=1e-5)
    assert m_perfect["precision"] == pytest.approx(1.0, abs=1e-5)
    assert m_perfect["recall"] == pytest.approx(1.0, abs=1e-5)

    m_empty = compute_segmentation_metrics(
        torch.full((1, 1, 8, 8), -10.0), torch.zeros((1, 1, 8, 8))
    )
    assert m_empty["iou"] == 1.0


def test_lora_inject_export_and_merge_equivalence():
    torch.manual_seed(0)
    base_model = _TinySam1(img_size=32, embed_dim=16)
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        orig_out = base_model.image_encoder(x)

    replaced = inject_lora(
        base_model.image_encoder, rank=4, alpha=8.0, target_names=("qkv", "proj")
    )
    assert replaced == 2
    assert isinstance(base_model.image_encoder.attn.qkv, LoRALinear)

    # Zero-initialized lora_B means output matches original exactly at step 0
    with torch.no_grad():
        init_lora_out = base_model.image_encoder(x)
    assert torch.allclose(orig_out, init_lora_out, atol=1e-6)

    # Perturb lora_B so LoRA has a non-trivial delta
    with torch.no_grad():
        base_model.image_encoder.attn.qkv.lora_B.weight.fill_(0.25)
        base_model.image_encoder.attn.proj.lora_B.weight.fill_(-0.15)
        adapted_out = base_model.image_encoder(x)
    assert not torch.allclose(orig_out, adapted_out)

    # get_merged_state_dict must not mutate the live model and must load strictly
    merged_sd = get_merged_state_dict(base_model)
    assert isinstance(base_model.image_encoder.attn.qkv, LoRALinear)
    assert "image_encoder.attn.qkv.weight" in merged_sd
    assert "image_encoder.attn.qkv.lora_A.weight" not in merged_sd

    fresh_vanilla = _TinySam1(img_size=32, embed_dim=16)
    fresh_vanilla.load_state_dict(merged_sd, strict=True)
    with torch.no_grad():
        reloaded_out = fresh_vanilla.image_encoder(x)
    assert torch.allclose(adapted_out, reloaded_out, atol=1e-5)

    # In-place merge_lora also preserves exact outputs
    merged_count = merge_lora(base_model.image_encoder)
    assert merged_count == 2
    assert isinstance(base_model.image_encoder.attn.qkv, nn.Linear)
    with torch.no_grad():
        in_place_out = base_model.image_encoder(x)
    assert torch.allclose(adapted_out, in_place_out, atol=1e-5)


# ---------------------------------------------------------------------------
# SamGeoFinetuner end-to-end training tests (SAM 1 & SAM 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("model_version", ["sam", "sam2"])
@pytest.mark.parametrize("prompt_type", ["box", "point", "both", "none"])
def test_finetuner_trains_all_prompt_modes(tmp_path, model_version, prompt_type):
    torch.manual_seed(42)
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=64
    )

    train_ds = GeoSAMDataset(
        image_paths=summary["image_paths"][:3],
        mask_paths=summary["mask_paths"][:3],
        prompt_type=prompt_type,
        bbox_shift=2,
        seed=42,
    )
    val_ds = GeoSAMDataset(
        image_paths=summary["image_paths"][3:],
        mask_paths=summary["mask_paths"][3:],
        prompt_type=prompt_type,
        bbox_shift=0,
        seed=42,
    )

    tiny_model = (
        _TinySam1(img_size=64) if model_version == "sam" else _TinySam2(image_size=64)
    )
    finetuner = SamGeoFinetuner(
        model_version=model_version,
        model=tiny_model,
        device="cpu",
        freeze_image_encoder=True,
        freeze_prompt_encoder=True,
        freeze_mask_decoder=False,
        use_lora=True,
        lora_rank=2,
    )

    trainable, total = finetuner.trainable_parameters()
    assert 0 < trainable < total
    assert finetuner.lora_layer_count == 2

    out_dir = tmp_path / f"ckpt_{model_version}_{prompt_type}"
    seen_epochs: List[int] = []
    history = finetuner.train(
        train_dataset=train_ds,
        val_dataset=val_ds,
        output_dir=out_dir,
        epochs=3,
        batch_size=2,
        lr=1e-2,
        grad_accum_steps=2,
        mixed_precision=False,
        show_progress=False,
        callback=lambda ep, _: seen_epochs.append(ep),
    )

    assert seen_epochs == [1, 2, 3]
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3
    assert history["best_checkpoint"] is not None and os.path.exists(
        history["best_checkpoint"]
    )
    assert history["last_checkpoint"] is not None and os.path.exists(
        history["last_checkpoint"]
    )
    assert (out_dir / "history.json").exists()

    with open(out_dir / "history.json", encoding="utf-8") as f:
        saved_hist = json.load(f)
    assert len(saved_hist["train_loss"]) == 3

    # Verify saved checkpoint loads cleanly into a vanilla (non-LoRA) model
    vanilla = (
        _TinySam1(img_size=64) if model_version == "sam" else _TinySam2(image_size=64)
    )
    ckpt = torch.load(history["best_checkpoint"], map_location="cpu", weights_only=True)
    if model_version == "sam":
        vanilla.load_state_dict(ckpt, strict=True)
    else:
        assert "model" in ckpt
        vanilla.load_state_dict(ckpt["model"], strict=True)

    eval_stats = finetuner.evaluate(val_ds, batch_size=2, mixed_precision=False)
    assert set(eval_stats.keys()) == {"loss", "iou", "dice", "precision", "recall"}
    assert 0.0 <= eval_stats["iou"] <= 1.0
    assert 0.0 <= eval_stats["dice"] <= 1.0


def test_finetuner_loss_decreases_and_multimask_output(tmp_path):
    torch.manual_seed(0)
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=64
    )
    ds = GeoSAMDataset(
        image_paths=summary["image_paths"],
        mask_paths=summary["mask_paths"],
        prompt_type="box",
        bbox_shift=0,
        seed=0,
    )

    finetuner = SamGeoFinetuner(
        model_version="sam",
        model=_TinySam1(img_size=64),
        device="cpu",
        freeze_image_encoder=False,
        freeze_prompt_encoder=False,
        freeze_mask_decoder=False,
        multimask_output=True,
    )
    history = finetuner.train(
        train_dataset=ds,
        output_dir=tmp_path / "out_mm",
        epochs=6,
        batch_size=2,
        lr=2e-2,
        scheduler="step",
        mixed_precision=False,
        show_progress=False,
    )
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_finetuner_with_torchgeo_dataset(tmp_path):
    pytest.importorskip("torchgeo")
    img_dir = tmp_path / "img"
    msk_dir = tmp_path / "msk"
    img_dir.mkdir()
    msk_dir.mkdir()

    transform = from_origin(500000.0, 4000000.0, 1.0, 1.0)
    img = np.full((3, 128, 128), 40, dtype=np.uint8)
    msk = np.zeros((1, 128, 128), dtype=np.uint8)
    img[:, 24:104, 24:104] = 220
    msk[0, 24:104, 24:104] = 1

    with rasterio.open(
        img_dir / "a.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(img)
    with rasterio.open(
        msk_dir / "a.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(msk)

    tg_ds = TorchGeoSAMDataset(
        image_paths=str(img_dir),
        mask_paths=str(msk_dir),
        patch_size=64,
        length=4,
        sampler_type="random",
        prompt_type="box",
        seed=0,
    )
    finetuner = SamGeoFinetuner(
        model_version="sam",
        model=_TinySam1(img_size=64),
        device="cpu",
    )
    history = finetuner.train(
        train_dataset=tg_ds,
        output_dir=tmp_path / "tg_out",
        epochs=2,
        batch_size=2,
        mixed_precision=False,
        show_progress=False,
    )
    assert len(history["train_loss"]) == 2
    assert os.path.exists(history["best_checkpoint"])


def test_finetuner_error_handling():
    with pytest.raises(ValueError, match="model_version"):
        SamGeoFinetuner(model_version="sam99", model=_TinySam1(img_size=32))

    # Freezing everything without LoRA raises on train()
    finetuner = SamGeoFinetuner(
        model_version="sam",
        model=_TinySam1(img_size=32),
        device="cpu",
        freeze_image_encoder=True,
        freeze_prompt_encoder=True,
        freeze_mask_decoder=True,
        use_lora=False,
    )
    assert finetuner.trainable_parameters()[0] == 0
    with pytest.raises(RuntimeError, match="No trainable parameters"):
        finetuner.train(train_dataset=[], epochs=1, show_progress=False)  # type: ignore[arg-type]


class _TinySam3Output:
    def __init__(
        self,
        pred_masks: torch.Tensor,
        pred_boxes: torch.Tensor,
        pred_logits: torch.Tensor,
        presence_logits: torch.Tensor,
        semantic_seg: torch.Tensor,
    ) -> None:
        self.pred_masks = pred_masks
        self.pred_boxes = pred_boxes
        self.pred_logits = pred_logits
        self.presence_logits = presence_logits
        self.semantic_seg = semantic_seg


class _TinySam3VisionEncoder(nn.Module):
    def __init__(self, embed_dim: int = 16) -> None:
        super().__init__()
        self.stem = nn.Conv2d(3, embed_dim, kernel_size=4, stride=4)
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.o_proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feat = F.gelu(self.stem(pixel_values))
        b, c, h, w = feat.shape
        tok = feat.flatten(2).transpose(1, 2)
        out = self.o_proj(self.v_proj(tok) + 0.05 * self.q_proj(tok) * self.k_proj(tok))
        return feat + out.transpose(1, 2).reshape(b, c, h, w)


class _TinySam3(nn.Module):
    """Minimal SAM 3 stand-in matching transformers.Sam3Model interface."""

    def __init__(self, image_size: int = 64, embed_dim: int = 16, num_queries: int = 6):
        super().__init__()
        self.image_size = image_size
        self.num_queries = num_queries
        self.vision_encoder = _TinySam3VisionEncoder(embed_dim=embed_dim)
        self.text_encoder = nn.Embedding(16, embed_dim)
        self.text_projection = nn.Linear(embed_dim, embed_dim)
        self.detr_encoder = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1)
        self.detr_decoder = nn.Linear(embed_dim, num_queries * embed_dim)
        self.box_head = nn.Linear(embed_dim, 4)
        self.dot_product_scoring = nn.Linear(embed_dim, 1)
        self.presence_head = nn.Linear(embed_dim, 1)
        self.mask_decoder = nn.Conv2d(embed_dim, num_queries + 1, kernel_size=1)

    def get_text_features(
        self, input_ids: torch.Tensor, attention_mask=None, return_dict: bool = True
    ) -> torch.Tensor:
        return self.text_projection(self.text_encoder(input_ids).mean(dim=1))

    def forward(
        self,
        pixel_values: Optional[torch.Tensor] = None,
        vision_embeds: Optional[torch.Tensor] = None,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        text_embeds: Optional[torch.Tensor] = None,
    ) -> _TinySam3Output:
        feats = (
            vision_embeds
            if vision_embeds is not None
            else self.vision_encoder(pixel_values)
        )
        text_f = (
            text_embeds
            if text_embeds is not None
            else self.get_text_features(input_ids, attention_mask=attention_mask)
        )
        b = feats.shape[0]
        enc = F.relu(self.detr_encoder(feats + text_f.unsqueeze(-1).unsqueeze(-1)))
        pooled = enc.mean(dim=(-2, -1))
        queries = self.detr_decoder(pooled).view(b, self.num_queries, -1)
        pred_logits = self.dot_product_scoring(queries).squeeze(-1)
        raw_boxes = self.box_head(queries).sigmoid()
        x0 = torch.minimum(raw_boxes[..., 0], raw_boxes[..., 2])
        y0 = torch.minimum(raw_boxes[..., 1], raw_boxes[..., 3])
        x1 = torch.maximum(raw_boxes[..., 0], raw_boxes[..., 2])
        y1 = torch.maximum(raw_boxes[..., 1], raw_boxes[..., 3])
        pred_boxes = torch.stack([x0, y0, x1, y1], dim=-1)
        presence_logits = self.presence_head(pooled)
        masks_all = self.mask_decoder(enc)
        pred_masks = masks_all[:, : self.num_queries]
        semantic_seg = masks_all[:, self.num_queries :]
        return _TinySam3Output(
            pred_masks=pred_masks,
            pred_boxes=pred_boxes,
            pred_logits=pred_logits,
            presence_logits=presence_logits,
            semantic_seg=semantic_seg,
        )


def test_finetuner_sam3_with_lora_and_instances(tmp_path):
    torch.manual_seed(42)
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=64
    )

    train_ds = GeoSAMDataset(
        image_paths=summary["image_paths"][:3],
        mask_paths=summary["mask_paths"][:3],
        text_prompt="building",
        return_all_instances=True,
        seed=42,
    )
    val_ds = GeoSAMDataset(
        image_paths=summary["image_paths"][3:],
        mask_paths=summary["mask_paths"][3:],
        text_prompt="building",
        return_all_instances=True,
        seed=42,
    )

    sample0 = train_ds[0]
    assert sample0["text_prompt"] == "building"
    assert sample0["instance_masks"].shape[0] >= 1
    assert sample0["instance_boxes"].shape == (sample0["instance_masks"].shape[0], 4)

    finetuner = SamGeoFinetuner(
        model_version="sam3",
        model=_TinySam3(image_size=64),
        device="cpu",
        freeze_image_encoder=True,
        freeze_prompt_encoder=True,
        freeze_mask_decoder=False,
        use_lora=True,
        lora_rank=2,
        text_prompt="building",
    )
    assert finetuner.lora_layer_count == 4
    trainable, total = finetuner.trainable_parameters()
    assert 0 < trainable < total

    history = finetuner.train(
        train_dataset=train_ds,
        val_dataset=val_ds,
        output_dir=tmp_path / "out_sam3",
        epochs=3,
        batch_size=2,
        lr=1e-2,
        mixed_precision=False,
        show_progress=False,
    )
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3
    assert os.path.exists(history["best_checkpoint"])

    # Verify merged checkpoint loads strictly into a vanilla _TinySam3
    vanilla = _TinySam3(image_size=64)
    ckpt = torch.load(history["best_checkpoint"], map_location="cpu", weights_only=True)
    vanilla.load_state_dict(ckpt["model"], strict=True)


def test_load_merged_checkpoint_into_lora_finetuner(tmp_path):
    torch.manual_seed(0)
    ft = SamGeoFinetuner(
        model_version="sam",
        model=_TinySam1(img_size=32),
        device="cpu",
        use_lora=True,
        lora_rank=2,
    )
    with torch.no_grad():
        ft.model.image_encoder.attn.qkv.lora_B.weight.fill_(0.2)
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        expected = ft.model.image_encoder(x)

    ckpt_path = tmp_path / "merged.pth"
    ft.save_checkpoint(ckpt_path, merge_lora=True)

    ft_reloaded = SamGeoFinetuner(
        model_version="sam",
        model=_TinySam1(img_size=32),
        device="cpu",
        use_lora=True,
        lora_rank=2,
    )
    ft_reloaded.load_checkpoint(ckpt_path, strict=True)
    with torch.no_grad():
        actual = ft_reloaded.model.image_encoder(x)
    assert torch.allclose(expected, actual, atol=1e-5)


def test_sam_loss_shape_alignment_and_iou_mismatch():
    sam_loss = SAMLoss(iou_weight=1.0)
    logits = torch.zeros((2, 1, 8, 8))
    target_single = torch.ones((1, 1, 8, 8))
    # Broadcasting single target across 2 masks with matching 2 IoU predictions works
    loss = sam_loss(logits, target_single, iou_predictions=torch.zeros((2, 1)))
    assert torch.isfinite(loss)

    # Mismatched IoU prediction count raises ValueError instead of silently broadcasting
    with pytest.raises(ValueError, match="iou_predictions"):
        sam_loss(logits, target_single, iou_predictions=torch.zeros((3, 1)))


def test_extract_instances_bool_and_max_instances():
    mask = np.zeros((32, 32), dtype=np.uint8)
    mask[0:4, 0:4] = 1  # area 16
    mask[8:18, 8:18] = 2  # area 100
    mask[20:26, 20:26] = 3  # area 36

    inst_masks, inst_boxes = finetune._extract_instances_from_mask(
        mask, max_instances=2
    )
    assert inst_masks.dtype == torch.bool
    assert inst_masks.shape == (2, 32, 32)
    assert inst_boxes.shape == (2, 4)
    # Keeps the two largest instances (areas 100 and 36)
    areas = sorted(int(m.sum().item()) for m in inst_masks)
    assert areas == [36, 100]


def test_sam3_frozen_encoders_with_processor_objects(tmp_path):
    """Exercise the processor != None and frozen vision_embeds/text_embeds path."""
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=64
    )
    ds = GeoSAMDataset(
        image_paths=summary["image_paths"][:2],
        mask_paths=summary["mask_paths"][:2],
        text_prompt="building",
        return_all_instances=True,
        seed=0,
    )

    class _FakeProcessor:
        def __call__(self, images, text, return_tensors="pt"):
            b = len(images)
            return {
                "pixel_values": torch.zeros((b, 3, 64, 64), dtype=torch.float32),
                "input_ids": torch.ones((b, 4), dtype=torch.long),
                "attention_mask": torch.ones((b, 4), dtype=torch.long),
            }

    called = {"vision_embeds": False, "text_embeds": False}

    class _StrictSam3(_TinySam3):
        def forward(
            self,
            pixel_values=None,
            vision_embeds=None,
            input_ids=None,
            attention_mask=None,
            text_embeds=None,
        ):
            called["vision_embeds"] = vision_embeds is not None
            called["text_embeds"] = text_embeds is not None
            return super().forward(
                pixel_values=pixel_values,
                vision_embeds=vision_embeds,
                input_ids=input_ids,
                attention_mask=attention_mask,
                text_embeds=text_embeds,
            )

    ft = SamGeoFinetuner(
        model_version="sam3",
        model=_StrictSam3(image_size=64),
        processor=_FakeProcessor(),
        device="cpu",
        freeze_image_encoder=True,
        freeze_prompt_encoder=True,
        freeze_mask_decoder=False,
        use_lora=False,
    )
    stats = ft.evaluate(ds, batch_size=2, mixed_precision=False)
    assert called["vision_embeds"] is True
    assert called["text_embeds"] is True
    assert np.isfinite(stats["loss"])


def test_prepare_training_tiles_cleans_stale_tiles_same_prefix(tmp_path):
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    out_dir = tmp_path / "tiles_reuse"
    first = prepare_training_tiles(
        img_path, msk_path, out_dir, tile_size=64, prefix="scene"
    )
    assert first["num_tiles"] == 4

    # Add an unrelated file and a prefix collision; both must survive
    keep_img = Path(first["images_dir"]) / "other_00000.tif"
    keep_img.write_bytes(b"keep")
    keep_collision = Path(first["images_dir"]) / "scene_extra_00000.tif"
    keep_collision.write_bytes(b"keep-collision")

    second = prepare_training_tiles(
        img_path, msk_path, out_dir, tile_size=128, prefix="scene"
    )
    assert second["num_tiles"] == 1
    remaining_scene = [
        p
        for p in Path(first["images_dir"]).glob("scene_*.tif")
        if p.name != "scene_extra_00000.tif"
    ]
    assert len(remaining_scene) == 1
    assert keep_img.exists()
    assert keep_collision.exists()

    # Invalid mismatched mask dimensions must NOT delete existing tiles
    bad_msk = tmp_path / "bad_mask.tif"
    with rasterio.open(
        bad_msk,
        "w",
        driver="GTiff",
        height=32,
        width=32,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=from_origin(500000.0, 4000000.0, 1.0, 1.0),
    ) as dst:
        dst.write(np.zeros((32, 32), dtype=np.uint8), 1)
    with pytest.raises(ValueError, match="does not match"):
        prepare_training_tiles(
            img_path, bad_msk, out_dir, tile_size=128, prefix="scene"
        )
    assert Path(second["image_paths"][0]).exists()


def test_geosam_dataset_deterministic_validation_indexing(tmp_path):
    img_path, msk_path, _ = _write_synthetic_geotiff_and_labels(tmp_path)
    summary = prepare_training_tiles(
        img_path, msk_path, tmp_path / "tiles", tile_size=128
    )
    val_ds = GeoSAMDataset(
        image_paths=summary["image_paths"],
        mask_paths=summary["mask_paths"],
        prompt_type="box",
        bbox_shift=0,
        augment=False,
        seed=42,
    )
    first_call = val_ds[0]
    second_call = val_ds[0]
    neg_call = val_ds[-1]
    assert torch.equal(first_call["mask"], second_call["mask"])
    assert torch.equal(first_call["boxes"], second_call["boxes"])
    assert torch.equal(first_call["mask"], neg_call["mask"])


def test_torchgeo_dataset_picklable_and_refresh_queries(tmp_path):
    import pickle

    pytest.importorskip("torchgeo")
    img_dir = tmp_path / "img"
    msk_dir = tmp_path / "msk"
    img_dir.mkdir()
    msk_dir.mkdir()

    transform = from_origin(500000.0, 4000000.0, 1.0, 1.0)
    img = np.full((3, 128, 128), 80, dtype=np.uint8)
    msk = np.zeros((1, 128, 128), dtype=np.uint8)
    msk[0, 16:112, 16:112] = 1
    with rasterio.open(
        img_dir / "a.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=3,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(img)
    with rasterio.open(
        msk_dir / "a.tif",
        "w",
        driver="GTiff",
        height=128,
        width=128,
        count=1,
        dtype="uint8",
        crs="EPSG:32611",
        transform=transform,
    ) as dst:
        dst.write(msk)

    ds = TorchGeoSAMDataset(
        image_paths=str(img_dir),
        mask_paths=str(msk_dir),
        patch_size=64,
        length=4,
        sampler_type="random",
        seed=42,
    )
    initial_queries = list(ds._queries)
    ds.refresh_queries()
    assert ds._queries != initial_queries

    # Pickling must succeed even if _retry_iter was active
    ds._retry_iter = iter([1, 2])
    restored = pickle.loads(pickle.dumps(ds))
    assert restored._retry_iter is None
    assert restored[0]["image"].shape == (3, 64, 64)


def test_extract_instances_zero_and_negative_max():
    mask = np.ones((16, 16), dtype=np.uint8)
    empty_m, empty_b = finetune._extract_instances_from_mask(mask, max_instances=0)
    assert empty_m.shape == (0, 16, 16)
    assert empty_b.shape == (0, 4)
    with pytest.raises(ValueError, match="max_instances"):
        finetune._extract_instances_from_mask(mask, max_instances=-1)


def test_sam1_missing_explicit_checkpoint_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Checkpoint not found"):
        SamGeoFinetuner(
            model_version="sam",
            model_type="vit_b",
            checkpoint=str(tmp_path / "missing_sam.pth"),
            device="cpu",
        )


def test_top_level_exports():
    import samgeo

    for name in (
        "SamGeoFinetuner",
        "GeoSAMDataset",
        "TorchGeoSAMDataset",
        "SAMLoss",
        "DiceLoss",
        "FocalLoss",
        "LoRALinear",
        "prepare_training_tiles",
        "split_dataset_paths",
        "finetune_sam",
    ):
        assert hasattr(samgeo, name)
        assert hasattr(finetune, name)
