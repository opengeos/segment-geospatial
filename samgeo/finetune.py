"""Fine-tuning utilities for SAM, SAM 2, and SAM 3 on geospatial data.

This module provides end-to-end support for fine-tuning SAM 1 (``SamGeo``),
SAM 2 (``SamGeo2``), and SAM 3 (``SamGeo3``, Transformers backend) models on
custom geospatial imagery and annotations:

- **Data preparation**: :func:`prepare_training_tiles` tiles large GeoTIFFs
  paired with raster masks or vector labels (GeoJSON, GeoPackage, Shapefile)
  into training-ready image/mask patches.
- **Datasets**: :class:`GeoSAMDataset` loads paired raster/image tiles and
  masks with automatic prompt extraction (bounding boxes, points, text, or
  prompt-free) and geometric augmentations. :class:`TorchGeoSAMDataset`
  integrates with `TorchGeo <https://torchgeo.readthedocs.io/>`_ for on-the-fly
  spatial sampling from large geospatial rasters and vector layers.
- **Losses & metrics**: :class:`DiceLoss`, :class:`FocalLoss`,
  :class:`SAMLoss`, and :func:`compute_segmentation_metrics`.
- **Parameter-efficient fine-tuning**: Pure-PyTorch :class:`LoRALinear`,
  :func:`inject_lora`, :func:`merge_lora`, and :func:`get_merged_state_dict`
  allow low-rank adaptation of attention layers while exporting standard
  checkpoints directly compatible with :class:`samgeo.SamGeo`,
  :class:`samgeo.SamGeo2`, and :class:`samgeo.SamGeo3`.
- **Trainer**: :class:`SamGeoFinetuner` and :func:`finetune_sam` run training,
  validation, mixed-precision optimization, and checkpointing.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import random
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import torch
import torch.nn as nn
import torch.nn.functional as F
from rasterio.features import rasterize
from rasterio.windows import Window
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from samgeo import common

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".tif", ".tiff", ".png", ".jpg", ".jpeg")
VECTOR_EXTENSIONS = (".geojson", ".json", ".gpkg", ".shp", ".fgb", ".parquet")


# ---------------------------------------------------------------------------
# Geospatial training data preparation
# ---------------------------------------------------------------------------


def _rasterize_vector_to_window(
    gdf: gpd.GeoDataFrame,
    window_transform: Any,
    height: int,
    width: int,
    binary: bool = True,
    class_column: Optional[str] = None,
) -> np.ndarray:
    """Rasterize vector geometries into a 2D mask array for a tile window.

    Args:
        gdf: GeoDataFrame already in the target raster CRS.
        window_transform: Affine transform of the raster window.
        height: Height of the window in pixels.
        width: Width of the window in pixels.
        binary: If True, burn all geometries as value 1. If False, burn each
            feature with a unique 1-based instance ID (or values from
            ``class_column`` when provided).
        class_column: Optional column name providing integer burn values when
            ``binary=False``.

    Returns:
        np.ndarray: 2D mask array of shape ``(height, width)``.
    """
    if gdf.empty:
        return np.zeros((height, width), dtype=np.uint8 if binary else np.int32)

    if binary:
        shapes = (
            (geom, 1) for geom in gdf.geometry if geom is not None and not geom.is_empty
        )
        dtype = np.uint8
    elif class_column is not None:
        shapes = (
            (geom, int(val))
            for geom, val in zip(gdf.geometry, gdf[class_column], strict=False)
            if geom is not None and not geom.is_empty
        )
        dtype = np.int32
    else:
        shapes = (
            (geom, idx)
            for idx, geom in enumerate(gdf.geometry, start=1)
            if geom is not None and not geom.is_empty
        )
        dtype = np.int32

    shapes_list = list(shapes)
    if not shapes_list:
        return np.zeros((height, width), dtype=dtype)

    return rasterize(
        shapes=shapes_list,
        out_shape=(height, width),
        transform=window_transform,
        fill=0,
        dtype=dtype,
    )


def prepare_training_tiles(
    image_path: Union[str, os.PathLike],
    label_path: Union[str, os.PathLike],
    output_dir: Union[str, os.PathLike],
    tile_size: Union[int, Tuple[int, int]] = 512,
    overlap: int = 0,
    bands: Optional[List[int]] = None,
    binary: bool = True,
    class_column: Optional[str] = None,
    min_foreground_ratio: float = 0.001,
    max_nodata_ratio: float = 0.5,
    nodata_value: Optional[float] = None,
    prefix: str = "tile",
    pad_edges: bool = False,
) -> Dict[str, Any]:
    """Tile a large geospatial image and matching label source into training patches.

    Supports both raster masks (GeoTIFF with matching extent/grid) and vector
    annotations (GeoJSON, GeoPackage, Shapefile, etc.), automatically
    reprojecting vector labels to the image CRS when necessary.

    Args:
        image_path: Path to the input geospatial raster (e.g., GeoTIFF).
        label_path: Path to either a raster mask (``.tif``/``.tiff``) or a
            vector annotation file (``.geojson``, ``.gpkg``, ``.shp``, etc.).
        output_dir: Directory where ``images/`` and ``masks/`` subdirectories
            will be created.
        tile_size: Tile size in pixels as ``int`` (square) or ``(height, width)``.
            Defaults to 512.
        overlap: Overlap between adjacent tiles in pixels. Defaults to 0.
        bands: Optional list of three 1-based band indices to extract as RGB.
            If None, uses the first three bands (or repeats single band).
        binary: When ``label_path`` is a vector file, rasterize all features as
            binary foreground (1) if True, or assign unique instance IDs if
            False. Defaults to True.
        class_column: Optional attribute column name to burn as mask values when
            ``label_path`` is a vector file and ``binary=False``.
        min_foreground_ratio: Minimum fraction of non-zero mask pixels required
            to keep a tile. Set to 0.0 to keep all tiles including empty ones.
            Defaults to 0.001.
        max_nodata_ratio: Maximum allowed fraction of nodata pixels in an image
            tile. Tiles exceeding this threshold are skipped. Defaults to 0.5.
        nodata_value: Override nodata value for the input image. If None, uses
            the raster's metadata nodata value if defined.
        prefix: Filename prefix for saved tiles (``{prefix}_{index:05d}.tif``).
            Existing files matching that exact generated pattern in
            ``images/`` and ``masks/`` are replaced once inputs are validated;
            unrelated files are preserved. Defaults to ``"tile"``.
        pad_edges: If True, include partial edge tiles padded with zeros to
            ``tile_size``. If False, edge windows are shifted inward when the
            image is at least ``tile_size`` or skipped if smaller.
            Defaults to False.

    Returns:
        dict: Summary dictionary with keys ``"images_dir"``, ``"masks_dir"``,
        ``"image_paths"``, ``"mask_paths"``, and ``"num_tiles"``.

    Raises:
        FileNotFoundError: If ``image_path`` or ``label_path`` does not exist.
        ValueError: If ``tile_size`` or ``overlap`` are invalid.
    """
    image_path = Path(image_path)
    label_path = Path(label_path)
    output_dir = Path(output_dir)

    if not image_path.exists():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if not label_path.exists():
        raise FileNotFoundError(f"Input label file not found: {label_path}")

    if isinstance(tile_size, int):
        tile_h = tile_w = tile_size
    else:
        tile_h, tile_w = int(tile_size[0]), int(tile_size[1])

    if tile_h <= 0 or tile_w <= 0:
        raise ValueError(f"tile_size must be positive, got {(tile_h, tile_w)}")
    if overlap < 0 or overlap >= min(tile_h, tile_w):
        raise ValueError(
            f"overlap must be in [0, min(tile_size)), got overlap={overlap} "
            f"for tile_size={(tile_h, tile_w)}"
        )

    images_dir = output_dir / "images"
    masks_dir = output_dir / "masks"

    is_vector = label_path.suffix.lower() in VECTOR_EXTENSIONS
    gdf = None
    mask_src = None

    with rasterio.open(image_path) as img_src:
        img_h, img_w = img_src.height, img_src.width
        img_crs = img_src.crs
        img_nodata = nodata_value if nodata_value is not None else img_src.nodata

        if is_vector:
            if label_path.suffix.lower() == ".parquet":
                gdf = gpd.read_parquet(label_path)
            else:
                gdf = gpd.read_file(label_path)
            if img_crs is not None and gdf.crs is not None and gdf.crs != img_crs:
                gdf = gdf.to_crs(img_crs)
            if not gdf.empty:
                _ = gdf.sindex  # Build spatial index once
        else:
            mask_src = rasterio.open(label_path)
            if mask_src.height != img_h or mask_src.width != img_w:
                mask_src.close()
                raise ValueError(
                    f"Image size {(img_h, img_w)} does not match raster mask "
                    f"size {(mask_src.height, mask_src.width)}."
                )

        try:
            images_dir.mkdir(parents=True, exist_ok=True)
            masks_dir.mkdir(parents=True, exist_ok=True)
            tile_pattern = re.compile(rf"^{re.escape(prefix)}_\d{{5}}\.tif$")
            for stale_dir in (images_dir, masks_dir):
                for entry in stale_dir.iterdir():
                    if entry.is_file() and tile_pattern.match(entry.name):
                        entry.unlink()
            step_y = tile_h - overlap
            step_x = tile_w - overlap

            def _axis_offsets(length: int, size: int, step: int) -> List[int]:
                if length <= size:
                    return [0] if pad_edges or length == size else []
                offsets = list(range(0, length - size + 1, step))
                if offsets[-1] + size < length:
                    if pad_edges:
                        offsets.append(offsets[-1] + step)
                    else:
                        offsets.append(length - size)
                return offsets

            row_offsets = _axis_offsets(img_h, tile_h, step_y)
            col_offsets = _axis_offsets(img_w, tile_w, step_x)

            saved_images: List[str] = []
            saved_masks: List[str] = []
            tile_idx = 0

            for row_off in row_offsets:
                for col_off in col_offsets:
                    win_h = min(tile_h, img_h - row_off)
                    win_w = min(tile_w, img_w - col_off)
                    if win_h <= 0 or win_w <= 0:
                        continue

                    window = Window(col_off, row_off, win_w, win_h)
                    win_transform = img_src.window_transform(window)

                    if bands is not None:
                        raw = np.stack(
                            [img_src.read(b, window=window) for b in bands], axis=0
                        )
                    else:
                        raw = img_src.read(window=window)

                    if img_nodata is not None:
                        if isinstance(img_nodata, float) and math.isnan(img_nodata):
                            nodata_mask = np.all(np.isnan(raw), axis=0)
                        else:
                            nodata_mask = np.all(raw == img_nodata, axis=0)
                        if float(nodata_mask.mean()) > max_nodata_ratio:
                            continue

                    if is_vector:
                        minx, miny, maxx, maxy = rasterio.windows.bounds(
                            window, img_src.transform
                        )
                        if gdf is not None and not gdf.empty:
                            cand_idx = list(
                                gdf.sindex.intersection((minx, miny, maxx, maxy))
                            )
                            tile_gdf = gdf.iloc[cand_idx]
                        else:
                            tile_gdf = gdf
                        mask = _rasterize_vector_to_window(
                            tile_gdf,
                            win_transform,
                            win_h,
                            win_w,
                            binary=binary,
                            class_column=class_column,
                        )
                    else:
                        mask = mask_src.read(1, window=window)

                    if pad_edges and (win_h < tile_h or win_w < tile_w):
                        padded_raw = np.zeros(
                            (raw.shape[0], tile_h, tile_w), dtype=raw.dtype
                        )
                        padded_raw[:, :win_h, :win_w] = raw
                        raw = padded_raw
                        padded_mask = np.zeros((tile_h, tile_w), dtype=mask.dtype)
                        padded_mask[:win_h, :win_w] = mask
                        mask = padded_mask

                    fg_ratio = float((mask > 0).mean())
                    if fg_ratio < min_foreground_ratio:
                        continue

                    rgb = common.prepare_image_for_sam(raw, channel_axis=0)
                    out_h, out_w = rgb.shape[:2]

                    img_out = images_dir / f"{prefix}_{tile_idx:05d}.tif"
                    msk_out = masks_dir / f"{prefix}_{tile_idx:05d}.tif"

                    img_profile = {
                        "driver": "GTiff",
                        "height": out_h,
                        "width": out_w,
                        "count": 3,
                        "dtype": "uint8",
                        "crs": img_crs,
                        "transform": win_transform,
                    }
                    with rasterio.open(img_out, "w", **img_profile) as dst:
                        dst.write(np.moveaxis(rgb, -1, 0))

                    mask_dtype = "uint8" if mask.max() <= 255 else "int32"
                    msk_profile = {
                        "driver": "GTiff",
                        "height": out_h,
                        "width": out_w,
                        "count": 1,
                        "dtype": mask_dtype,
                        "crs": img_crs,
                        "transform": win_transform,
                    }
                    with rasterio.open(msk_out, "w", **msk_profile) as dst:
                        dst.write(mask.astype(mask_dtype), 1)

                    saved_images.append(str(img_out))
                    saved_masks.append(str(msk_out))
                    tile_idx += 1
        finally:
            if mask_src is not None:
                mask_src.close()

    return {
        "images_dir": str(images_dir),
        "masks_dir": str(masks_dir),
        "image_paths": saved_images,
        "mask_paths": saved_masks,
        "num_tiles": len(saved_images),
    }


def split_dataset_paths(
    image_paths: Sequence[Union[str, os.PathLike]],
    mask_paths: Sequence[Union[str, os.PathLike]],
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str], List[str]]:
    """Split paired image and mask paths into training and validation subsets.

    Args:
        image_paths: Sequence of image file paths.
        mask_paths: Sequence of corresponding mask file paths.
        val_ratio: Fraction of samples to reserve for validation in ``(0, 1)``.
            Defaults to 0.2.
        seed: Random seed for reproducible shuffling. Defaults to 42.

    Returns:
        Tuple of ``(train_images, train_masks, val_images, val_masks)``.

    Raises:
        ValueError: If lengths do not match, fewer than 2 samples are given,
            or ``val_ratio`` is outside ``(0, 1)``.
    """
    if len(image_paths) != len(mask_paths):
        raise ValueError(
            f"image_paths ({len(image_paths)}) and mask_paths ({len(mask_paths)}) "
            "must have the same length."
        )
    if len(image_paths) < 2:
        raise ValueError("At least 2 samples are required to split into train/val.")
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    indices = list(range(len(image_paths)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, int(round(len(indices) * val_ratio)))
    if val_count >= len(indices):
        val_count = len(indices) - 1

    val_idx = indices[:val_count]
    train_idx = indices[val_count:]

    train_images = [str(image_paths[i]) for i in train_idx]
    train_masks = [str(mask_paths[i]) for i in train_idx]
    val_images = [str(image_paths[i]) for i in val_idx]
    val_masks = [str(mask_paths[i]) for i in val_idx]
    return train_images, train_masks, val_images, val_masks


# ---------------------------------------------------------------------------
# Prompt extraction & dataset helpers
# ---------------------------------------------------------------------------


def _match_image_mask_dirs(
    images_dir: Union[str, os.PathLike],
    masks_dir: Union[str, os.PathLike],
) -> Tuple[List[str], List[str]]:
    """Match image files in ``images_dir`` to mask files in ``masks_dir`` by stem."""
    images_dir = Path(images_dir)
    masks_dir = Path(masks_dir)

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Masks directory not found: {masks_dir}")

    mask_by_stem: Dict[str, Path] = {}
    for p in sorted(masks_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS:
            mask_by_stem[p.stem] = p

    image_paths: List[str] = []
    mask_paths: List[str] = []
    for p in sorted(images_dir.iterdir()):
        if (
            p.is_file()
            and p.suffix.lower() in IMAGE_EXTENSIONS
            and p.stem in mask_by_stem
        ):
            image_paths.append(str(p))
            mask_paths.append(str(mask_by_stem[p.stem]))

    if not image_paths:
        raise ValueError(
            f"No matching image/mask pairs found between {images_dir} and {masks_dir}."
        )
    return image_paths, mask_paths


def _read_mask_array(mask_path: Union[str, os.PathLike]) -> np.ndarray:
    """Read a 2D mask array from a GeoTIFF or standard image file."""
    path_str = str(mask_path)
    if path_str.lower().endswith((".tif", ".tiff")):
        with rasterio.open(path_str) as src:
            mask = src.read(1)
        return mask

    mask = cv2.imread(path_str, cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise ValueError(f"Unable to read mask file: {path_str}")
    if mask.ndim == 3:
        mask = mask[..., 0]
    return mask


def extract_prompts_from_mask(
    mask: np.ndarray,
    prompt_type: str = "box",
    bbox_shift: int = 5,
    num_pos_points: int = 1,
    num_neg_points: int = 0,
    instance_mode: str = "random",
    split_connected_components: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, torch.Tensor]]:
    """Extract a binary target mask and SAM prompt tensors from a raw mask.

    Args:
        mask: 2D numpy mask array (binary or integer instance IDs where 0 is
            background).
        prompt_type: One of ``"box"``, ``"point"``, ``"both"``, or ``"none"``.
        bbox_shift: Maximum random pixel jitter added to each bounding box edge.
            Set to 0 for exact tight boxes. Defaults to 5.
        num_pos_points: Number of foreground points to sample when
            ``prompt_type`` is ``"point"`` or ``"both"``. Defaults to 1.
        num_neg_points: Number of background points to sample when
            ``prompt_type`` is ``"point"`` or ``"both"``. Defaults to 0.
        instance_mode: ``"random"`` selects one random non-zero instance ID from
            multi-instance masks; ``"union"`` combines all non-zero pixels into
            one binary mask. Defaults to ``"random"``.
        split_connected_components: When True and the mask has only one
            non-zero value, split disconnected regions with
            ``cv2.connectedComponents`` before applying ``instance_mode``.
            Defaults to False.
        rng: Optional ``numpy.random.Generator`` for deterministic sampling.

    Returns:
        Tuple of ``(binary_mask, prompts_dict)`` where ``binary_mask`` is a 2D
        float32 array in ``{0.0, 1.0}`` and ``prompts_dict`` contains optional
        keys ``"boxes"`` (shape ``(4,)``), ``"point_coords"`` (shape ``(N, 2)``),
        and ``"point_labels"`` (shape ``(N,)``).
    """
    if prompt_type not in ("box", "point", "both", "none"):
        raise ValueError(
            f"prompt_type must be one of 'box', 'point', 'both', 'none'; "
            f"got '{prompt_type}'."
        )
    if instance_mode not in ("random", "union"):
        raise ValueError(
            f"instance_mode must be 'random' or 'union'; got '{instance_mode}'."
        )

    if rng is None:
        rng = np.random.default_rng()

    h, w = mask.shape[:2]
    working_mask = mask

    if split_connected_components and instance_mode == "random":
        unique_fg = np.unique(working_mask)
        unique_fg = unique_fg[unique_fg > 0]
        if len(unique_fg) == 1:
            _, cc_mask = cv2.connectedComponents((working_mask > 0).astype(np.uint8))
            working_mask = cc_mask

    unique_ids = np.unique(working_mask)
    fg_ids = unique_ids[unique_ids > 0]

    if len(fg_ids) == 0:
        binary_mask = np.zeros((h, w), dtype=np.float32)
    elif instance_mode == "union" or len(fg_ids) == 1:
        binary_mask = (working_mask > 0).astype(np.float32)
    else:
        chosen_id = fg_ids[int(rng.integers(0, len(fg_ids)))]
        binary_mask = (working_mask == chosen_id).astype(np.float32)

    prompts: Dict[str, torch.Tensor] = {}
    ys, xs = np.where(binary_mask > 0)
    has_fg = len(xs) > 0

    if prompt_type in ("box", "both"):
        if has_fg:
            x_min = int(xs.min())
            x_max = int(xs.max())
            y_min = int(ys.min())
            y_max = int(ys.max())
            if bbox_shift > 0:
                x_min = max(0, x_min - int(rng.integers(0, bbox_shift + 1)))
                x_max = min(w - 1, x_max + int(rng.integers(0, bbox_shift + 1)))
                y_min = max(0, y_min - int(rng.integers(0, bbox_shift + 1)))
                y_max = min(h - 1, y_max + int(rng.integers(0, bbox_shift + 1)))
            if x_max <= x_min and w > 1:
                x_max = min(w - 1, x_min + 1)
                x_min = max(0, x_max - 1)
            if y_max <= y_min and h > 1:
                y_max = min(h - 1, y_min + 1)
                y_min = max(0, y_max - 1)
            box = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)
        else:
            box = np.array(
                [0.0, 0.0, float(max(1, w - 1)), float(max(1, h - 1))], dtype=np.float32
            )
        prompts["boxes"] = torch.from_numpy(box)

    if prompt_type in ("point", "both"):
        coords_list: List[np.ndarray] = []
        labels_list: List[int] = []

        if has_fg and num_pos_points > 0:
            replace = len(xs) < num_pos_points
            chosen = rng.choice(len(xs), size=num_pos_points, replace=replace)
            for idx in chosen:
                coords_list.append(np.array([xs[idx], ys[idx]], dtype=np.float32))
                labels_list.append(1)

        bg_ys, bg_xs = np.where(binary_mask == 0)
        n_neg = num_neg_points if has_fg else max(1, num_neg_points)
        if len(bg_xs) > 0 and n_neg > 0:
            replace = len(bg_xs) < n_neg
            chosen = rng.choice(len(bg_xs), size=n_neg, replace=replace)
            for idx in chosen:
                coords_list.append(np.array([bg_xs[idx], bg_ys[idx]], dtype=np.float32))
                labels_list.append(0)

        if not coords_list:
            # Degenerate all-foreground mask with 0 positive points requested
            coords_list.append(np.array([w / 2.0, h / 2.0], dtype=np.float32))
            labels_list.append(1 if has_fg else 0)

        prompts["point_coords"] = torch.from_numpy(np.stack(coords_list, axis=0))
        prompts["point_labels"] = torch.tensor(labels_list, dtype=torch.long)

    return binary_mask, prompts


def _apply_geometric_augmentations(
    image: np.ndarray,
    mask: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply random flips and 90-degree rotations consistently to image and mask."""
    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[:, ::-1, :])
        mask = np.ascontiguousarray(mask[:, ::-1])
    if rng.random() < 0.5:
        image = np.ascontiguousarray(image[::-1, :, :])
        mask = np.ascontiguousarray(mask[::-1, :])
    k = int(rng.integers(0, 4))
    if k > 0:
        image = np.ascontiguousarray(np.rot90(image, k, axes=(0, 1)))
        mask = np.ascontiguousarray(np.rot90(mask, k, axes=(0, 1)))
    return image, mask


class GeoSAMDataset(Dataset):
    """PyTorch Dataset of paired geospatial/RGB images and segmentation masks.

    Each item returns a dictionary containing the RGB image tensor, binary
    target mask, original spatial dimensions, and automatically extracted
    prompts (bounding box, points, both, or none).

    Args:
        image_paths: Explicit list of image file paths. Mutually exclusive with
            ``images_dir``.
        mask_paths: Explicit list of mask file paths matching ``image_paths``.
        images_dir: Directory of image tiles matched by filename stem against
            ``masks_dir``.
        masks_dir: Directory of mask tiles matched by filename stem against
            ``images_dir``.
        bands: Optional list of three 1-based band indices for multi-band
            GeoTIFF images.
        prompt_type: Prompt mode: ``"box"`` (default), ``"point"``, ``"both"``,
            or ``"none"``.
        bbox_shift: Random pixel perturbation for bounding box prompts.
            Defaults to 5.
        num_pos_points: Number of foreground point prompts when using point
            prompts. Defaults to 1.
        num_neg_points: Number of background point prompts when using point
            prompts. Defaults to 0.
        instance_mode: ``"random"`` (sample one object per multi-instance mask)
            or ``"union"`` (merge all foreground pixels). Defaults to
            ``"random"``.
        split_connected_components: If True, split binary masks into connected
            components when sampling instances. Defaults to False.
        augment: If True, apply random horizontal/vertical flips and 90-degree
            rotations. Defaults to False.
        target_size: Optional ``(height, width)`` or ``int`` to resize images
            and masks before prompt extraction. Defaults to None (keep native
            tile size).
        text_prompt: Optional concept text prompt (e.g., ``"building"``) stored
            on each sample for SAM 3 fine-tuning. Defaults to None.
        return_all_instances: If True, include ``"instance_masks"`` (shape
            ``(M, H, W)``) and normalized ``"instance_boxes"`` (shape
            ``(M, 4)``) for all foreground instances in the tile (useful for
            SAM 3 fine-tuning). Defaults to False.
        max_instances: Optional cap on the number of instances returned per
            tile when ``return_all_instances=True`` (keeps the largest
            instances by pixel area). Defaults to None.
        seed: Optional random seed for deterministic prompt sampling and
            augmentations.
    """

    def __init__(
        self,
        image_paths: Optional[Sequence[Union[str, os.PathLike]]] = None,
        mask_paths: Optional[Sequence[Union[str, os.PathLike]]] = None,
        images_dir: Optional[Union[str, os.PathLike]] = None,
        masks_dir: Optional[Union[str, os.PathLike]] = None,
        bands: Optional[List[int]] = None,
        prompt_type: str = "box",
        bbox_shift: int = 5,
        num_pos_points: int = 1,
        num_neg_points: int = 0,
        instance_mode: str = "random",
        split_connected_components: bool = False,
        augment: bool = False,
        target_size: Optional[Union[int, Tuple[int, int]]] = None,
        text_prompt: Optional[str] = None,
        return_all_instances: bool = False,
        max_instances: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        if images_dir is not None and masks_dir is not None:
            resolved_images, resolved_masks = _match_image_mask_dirs(
                images_dir, masks_dir
            )
        elif image_paths is not None and mask_paths is not None:
            if len(image_paths) != len(mask_paths):
                raise ValueError(
                    f"image_paths ({len(image_paths)}) and mask_paths "
                    f"({len(mask_paths)}) must have the same length."
                )
            if len(image_paths) == 0:
                raise ValueError("image_paths and mask_paths must not be empty.")
            resolved_images = [str(p) for p in image_paths]
            resolved_masks = [str(p) for p in mask_paths]
        else:
            raise ValueError(
                "Provide either (image_paths, mask_paths) or (images_dir, masks_dir)."
            )

        if prompt_type not in ("box", "point", "both", "none"):
            raise ValueError(
                f"prompt_type must be one of 'box', 'point', 'both', 'none'; "
                f"got '{prompt_type}'."
            )

        self.image_paths = resolved_images
        self.mask_paths = resolved_masks
        self.bands = bands
        self.prompt_type = prompt_type
        self.bbox_shift = bbox_shift
        self.num_pos_points = num_pos_points
        self.num_neg_points = num_neg_points
        self.instance_mode = instance_mode
        self.split_connected_components = split_connected_components
        self.augment = augment
        self.target_size = (
            (target_size, target_size)
            if isinstance(target_size, int)
            else (
                (int(target_size[0]), int(target_size[1]))
                if target_size is not None
                else None
            )
        )
        self.text_prompt = text_prompt
        self.return_all_instances = return_all_instances
        self.max_instances = max_instances
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._worker_seeded_id: Optional[int] = None

    def _get_item_rng(self, idx: int) -> np.random.Generator:
        if not self.augment and self.seed is not None:
            return np.random.default_rng([self.seed, idx % len(self)])
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and self._worker_seeded_id != worker_info.id:
            base_seed = worker_info.seed if self.seed is None else self.seed
            self.rng = np.random.default_rng([base_seed, worker_info.id])
            self._worker_seeded_id = worker_info.id
        return self.rng

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        image = common.read_image_for_sam(self.image_paths[idx], bands=self.bands)
        mask = _read_mask_array(self.mask_paths[idx])
        item_rng = self._get_item_rng(idx)

        if mask.shape[:2] != image.shape[:2]:
            mask = cv2.resize(
                mask.astype(np.float32),
                (image.shape[1], image.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(mask.dtype)

        if self.target_size is not None:
            th, tw = self.target_size
            image = cv2.resize(image, (tw, th), interpolation=cv2.INTER_LINEAR)
            mask = cv2.resize(
                mask.astype(np.float32), (tw, th), interpolation=cv2.INTER_NEAREST
            ).astype(mask.dtype)

        if self.augment:
            image, mask = _apply_geometric_augmentations(image, mask, item_rng)

        binary_mask, prompts = extract_prompts_from_mask(
            mask,
            prompt_type=self.prompt_type,
            bbox_shift=self.bbox_shift,
            num_pos_points=self.num_pos_points,
            num_neg_points=self.num_neg_points,
            instance_mode=self.instance_mode,
            split_connected_components=self.split_connected_components,
            rng=item_rng,
        )

        # HWC uint8 -> CHW float32 in [0, 255]
        image_tensor = torch.from_numpy(
            np.ascontiguousarray(np.moveaxis(image, -1, 0))
        ).float()
        mask_tensor = torch.from_numpy(binary_mask).unsqueeze(0).float()

        sample: Dict[str, Any] = {
            "image": image_tensor,
            "mask": mask_tensor,
            "original_size": (image.shape[0], image.shape[1]),
            "image_path": self.image_paths[idx],
            "mask_path": self.mask_paths[idx],
        }
        if self.text_prompt is not None:
            sample["text_prompt"] = self.text_prompt
        if self.return_all_instances:
            inst_masks, inst_boxes = _extract_instances_from_mask(
                mask, max_instances=self.max_instances
            )
            sample["instance_masks"] = inst_masks
            sample["instance_boxes"] = inst_boxes
            sample["mask"] = torch.from_numpy((mask > 0).astype(np.float32)).unsqueeze(
                0
            )
        sample.update(prompts)
        return sample


def _build_torchgeo_subdataset(
    kind: str,
    paths: Any,
    filename_glob: str,
    crs: Any = None,
    res: Any = None,
) -> Any:
    """Construct a picklable TorchGeo RasterDataset or VectorDataset."""
    from torchgeo.datasets import RasterDataset, VectorDataset

    if kind == "image":

        class _PicklableImageRaster(RasterDataset):
            is_image = True

            def __reduce__(self):
                return (
                    _build_torchgeo_subdataset,
                    ("image", paths, filename_glob, crs, res),
                )

        _PicklableImageRaster.filename_glob = filename_glob
        return _PicklableImageRaster(paths, crs=crs, res=res)

    if kind == "mask":

        class _PicklableMaskRaster(RasterDataset):
            is_image = False

            def __reduce__(self):
                return (
                    _build_torchgeo_subdataset,
                    ("mask", paths, filename_glob, crs, res),
                )

        _PicklableMaskRaster.filename_glob = filename_glob
        return _PicklableMaskRaster(paths, crs=crs, res=res)

    class _PicklableVectorLabel(VectorDataset):
        def __reduce__(self):
            return (
                _build_torchgeo_subdataset,
                ("vector", paths, filename_glob, crs, res),
            )

    _PicklableVectorLabel.filename_glob = filename_glob
    return _PicklableVectorLabel(paths, crs=crs, res=res)


class TorchGeoSAMDataset(Dataset):
    """SAM fine-tuning dataset backed by TorchGeo for sampling large rasters.

    Uses ``torchgeo`` datasets and spatial samplers (``RandomGeoSampler`` or
    ``GridGeoSampler``) to sample patches directly from large georeferenced
    rasters and raster/vector masks on the fly without pre-tiling to disk.

    Requires ``torchgeo`` to be installed (``pip install torchgeo`` or
    ``pip install segment-geospatial[finetune]``).

    Args:
        geo_dataset: Optional pre-built TorchGeo ``GeoDataset`` (for example,
            ``image_dataset & mask_dataset``) whose samples contain ``"image"``
            and ``"mask"`` tensors. When omitted, provide ``image_paths`` and
            either ``mask_paths`` or ``vector_paths``.
        sampler: Optional pre-built TorchGeo ``GeoSampler``. When omitted, a
            ``RandomGeoSampler`` or ``GridGeoSampler`` is created according to
            ``sampler_type``.
        image_paths: Directory or list of GeoTIFF paths for imagery (used when
            ``geo_dataset`` is None).
        mask_paths: Directory or list of GeoTIFF paths for raster masks (used
            when ``geo_dataset`` is None).
        vector_paths: Directory or list of vector label paths (GeoJSON, GPKG,
            Shapefile) rasterized on the fly by TorchGeo ``VectorDataset``.
        image_glob: Glob pattern for discovering image rasters. Defaults to
            ``"*.tif"``.
        mask_glob: Glob pattern for discovering mask rasters. Defaults to
            ``"*.tif"``.
        vector_glob: Glob pattern for discovering vector label files. Defaults
            to ``"*.geojson"``.
        patch_size: Spatial patch size in pixels (``int`` or ``(h, w)``).
            Defaults to 512.
        length: Number of patches per epoch for ``sampler_type="random"``.
            Defaults to 100.
        stride: Stride in pixels for ``sampler_type="grid"``. Defaults to
            ``patch_size``.
        sampler_type: ``"random"`` (``RandomGeoSampler``) or ``"grid"``
            (``GridGeoSampler``). Defaults to ``"random"``.
        bands: Optional list of three 1-based band indices to extract as RGB.
        prompt_type: Prompt mode: ``"box"``, ``"point"``, ``"both"``, or
            ``"none"``. Defaults to ``"box"``.
        bbox_shift: Random pixel perturbation for bounding box prompts.
            Defaults to 5.
        num_pos_points: Number of foreground points for point prompts.
        num_neg_points: Number of background points for point prompts.
        instance_mode: ``"random"`` or ``"union"``. Defaults to ``"random"``.
        split_connected_components: Split binary masks into connected
            components when sampling instances. Defaults to False.
        augment: Apply random flips and 90-degree rotations. Defaults to False.
        skip_empty: For ``sampler_type="random"``, retry sampling up to
            ``max_retries`` times when a sampled patch contains no foreground
            pixels. Defaults to True.
        max_retries: Maximum retries when ``skip_empty=True``. Defaults to 20.
        text_prompt: Optional concept text prompt (e.g., ``"building"``) stored
            on each sample for SAM 3 fine-tuning. Defaults to None.
        return_all_instances: If True, include ``"instance_masks"`` and
            normalized ``"instance_boxes"`` for all foreground instances in the
            sampled patch. Defaults to False.
        max_instances: Optional cap on instances per patch when
            ``return_all_instances=True`` (keeps the largest instances).
            Defaults to None.
        seed: Optional random seed.

    Note:
        ``__len__`` is fixed at construction because spatial queries are
        materialized per epoch. :meth:`SamGeoFinetuner.train` automatically
        calls :meth:`refresh_queries` on the training dataset between epochs
        for ``sampler_type="random"``; validation datasets remain fixed across
        epochs (prefer ``sampler_type="grid"`` for validation).
    """

    def __init__(
        self,
        geo_dataset: Optional[Any] = None,
        sampler: Optional[Any] = None,
        image_paths: Optional[
            Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]]
        ] = None,
        mask_paths: Optional[
            Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]]
        ] = None,
        vector_paths: Optional[
            Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]]
        ] = None,
        image_glob: str = "*.tif",
        mask_glob: str = "*.tif",
        vector_glob: str = "*.geojson",
        patch_size: Union[int, Tuple[int, int]] = 512,
        length: int = 100,
        stride: Optional[Union[int, Tuple[int, int]]] = None,
        sampler_type: str = "random",
        bands: Optional[List[int]] = None,
        prompt_type: str = "box",
        bbox_shift: int = 5,
        num_pos_points: int = 1,
        num_neg_points: int = 0,
        instance_mode: str = "random",
        split_connected_components: bool = False,
        augment: bool = False,
        skip_empty: bool = True,
        max_retries: int = 20,
        text_prompt: Optional[str] = None,
        return_all_instances: bool = False,
        max_instances: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> None:
        try:
            from torchgeo.samplers import GridGeoSampler, RandomGeoSampler
        except ImportError as e:
            raise ImportError(
                "TorchGeoSAMDataset requires torchgeo. Install it with:\n"
                "\tpip install torchgeo\n"
                "or:\n"
                "\tpip install segment-geospatial[finetune]"
            ) from e

        if geo_dataset is None:
            if image_paths is None or (mask_paths is None and vector_paths is None):
                raise ValueError(
                    "Provide either geo_dataset or image_paths together with "
                    "mask_paths or vector_paths."
                )

            img_ds = _build_torchgeo_subdataset("image", image_paths, image_glob)

            if mask_paths is not None:
                lbl_ds = _build_torchgeo_subdataset(
                    "mask", mask_paths, mask_glob, crs=img_ds.crs, res=img_ds.res
                )
            else:
                lbl_ds = _build_torchgeo_subdataset(
                    "vector", vector_paths, vector_glob, crs=img_ds.crs, res=img_ds.res
                )

            geo_dataset = img_ds & lbl_ds

        if sampler is None:
            if sampler_type == "random":
                sampler_params = inspect.signature(RandomGeoSampler.__init__).parameters
                if "generator" in sampler_params:
                    gen = torch.Generator()
                    if seed is not None:
                        gen.manual_seed(seed)
                    sampler = RandomGeoSampler(
                        geo_dataset, size=patch_size, length=length, generator=gen
                    )
                else:
                    sampler = RandomGeoSampler(
                        geo_dataset, size=patch_size, length=length
                    )
            elif sampler_type == "grid":
                sampler = GridGeoSampler(
                    geo_dataset,
                    size=patch_size,
                    stride=stride if stride is not None else patch_size,
                )
            else:
                raise ValueError(
                    f"sampler_type must be 'random' or 'grid'; got '{sampler_type}'."
                )

        self.geo_dataset = geo_dataset
        self.sampler = sampler
        self.sampler_type = sampler_type
        self.bands = bands
        self.prompt_type = prompt_type
        self.bbox_shift = bbox_shift
        self.num_pos_points = num_pos_points
        self.num_neg_points = num_neg_points
        self.instance_mode = instance_mode
        self.split_connected_components = split_connected_components
        self.augment = augment
        self.skip_empty = skip_empty
        self.max_retries = max(1, int(max_retries))
        self.text_prompt = text_prompt
        self.return_all_instances = return_all_instances
        self.max_instances = max_instances
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self._worker_seeded_id: Optional[int] = None

        # Pre-materialize queries per epoch so every index maps to a distinct
        # patch and multi-worker DataLoaders do not duplicate samples. For
        # random sampling, call refresh_queries() between epochs (done
        # automatically by SamGeoFinetuner.train). For validation, prefer
        # sampler_type="grid" for deterministic spatial coverage.
        self._queries: List[Any] = list(sampler)
        self._retry_iter: Optional[Any] = None

    def __getstate__(self) -> Dict[str, Any]:
        state = self.__dict__.copy()
        state["_retry_iter"] = None
        state["_worker_seeded_id"] = None
        return state

    def refresh_queries(self) -> None:
        """Draw a fresh set of spatial queries for random sampling between epochs."""
        if self.sampler_type == "random":
            self._queries = list(self.sampler)
            self._retry_iter = None

    def _ensure_worker_seeded(self) -> None:
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and self._worker_seeded_id != worker_info.id:
            base_seed = worker_info.seed if self.seed is None else self.seed
            self.rng = np.random.default_rng([base_seed, worker_info.id])
            gen = getattr(self.sampler, "generator", None)
            if isinstance(gen, torch.Generator):
                worker_gen = torch.Generator()
                worker_gen.manual_seed(int(base_seed) + 100003 * (worker_info.id + 1))
                self.sampler.generator = worker_gen
                self._retry_iter = None
            self._worker_seeded_id = worker_info.id

    def __len__(self) -> int:
        return len(self._queries)

    def _fetch_raw_sample(self, idx: int) -> Dict[str, Any]:
        self._ensure_worker_seeded()
        sample = self.geo_dataset[self._queries[idx]]
        if self.sampler_type == "grid" or not self.skip_empty:
            return sample

        if bool((sample["mask"] > 0).any()):
            return sample

        for _ in range(self.max_retries - 1):
            if self._retry_iter is None:
                self._retry_iter = iter(self.sampler)
            try:
                query = next(self._retry_iter)
            except StopIteration:
                self._retry_iter = iter(self.sampler)
                query = next(self._retry_iter)
            sample = self.geo_dataset[query]
            if bool((sample["mask"] > 0).any()):
                return sample
        return sample

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw = self._fetch_raw_sample(idx)
        img_tensor = raw["image"]
        mask_tensor = raw["mask"]

        img_np = img_tensor.detach().cpu().numpy()
        rgb = common.prepare_image_for_sam(img_np, bands=self.bands, channel_axis=0)

        mask_np = mask_tensor.detach().cpu().numpy()
        if mask_np.ndim == 3:
            mask_np = mask_np[0]

        item_rng = (
            np.random.default_rng([self.seed, idx % len(self)])
            if (not self.augment and self.seed is not None)
            else self.rng
        )

        if self.augment:
            rgb, mask_np = _apply_geometric_augmentations(rgb, mask_np, item_rng)

        binary_mask, prompts = extract_prompts_from_mask(
            mask_np,
            prompt_type=self.prompt_type,
            bbox_shift=self.bbox_shift,
            num_pos_points=self.num_pos_points,
            num_neg_points=self.num_neg_points,
            instance_mode=self.instance_mode,
            split_connected_components=self.split_connected_components,
            rng=item_rng,
        )

        out: Dict[str, Any] = {
            "image": torch.from_numpy(
                np.ascontiguousarray(np.moveaxis(rgb, -1, 0))
            ).float(),
            "mask": torch.from_numpy(binary_mask).unsqueeze(0).float(),
            "original_size": (rgb.shape[0], rgb.shape[1]),
        }
        if self.text_prompt is not None:
            out["text_prompt"] = self.text_prompt
        if self.return_all_instances:
            inst_masks, inst_boxes = _extract_instances_from_mask(
                mask_np, max_instances=self.max_instances
            )
            out["instance_masks"] = inst_masks
            out["instance_boxes"] = inst_boxes
            out["mask"] = torch.from_numpy((mask_np > 0).astype(np.float32)).unsqueeze(
                0
            )
        out.update(prompts)
        return out


def collate_sam_batch(batch: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep a batch of SAM training samples as a list of dictionaries.

    Keeping samples as a list allows tiles with different native dimensions or
    different prompt sets to be processed cleanly in the same batch.
    """
    return batch


# ---------------------------------------------------------------------------
# Losses and evaluation metrics
# ---------------------------------------------------------------------------


class DiceLoss(nn.Module):
    """Soft binary Dice loss operating on raw mask logits.

    Args:
        smooth: Smoothing term in numerator and denominator to prevent division
            by zero. Defaults to 1.0.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits.float())
        targets = targets.float()
        probs_flat = probs.reshape(probs.shape[0], -1)
        targets_flat = targets.reshape(targets.shape[0], -1)
        intersection = (probs_flat * targets_flat).sum(dim=1)
        denom = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)
        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return (1.0 - dice).mean()


class FocalLoss(nn.Module):
    """Binary sigmoid focal loss operating on raw mask logits.

    Args:
        alpha: Balancing weight for positive pixels in ``[0, 1]``.
            Defaults to 0.25.
        gamma: Focusing parameter reducing loss on well-classified pixels.
            Defaults to 2.0.
    """

    def __init__(self, alpha: float = 0.25, gamma: float = 2.0) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        bce = F.binary_cross_entropy_with_logits(logits_f, targets_f, reduction="none")
        probs = torch.sigmoid(logits_f)
        p_t = probs * targets_f + (1.0 - probs) * (1.0 - targets_f)
        alpha_t = self.alpha * targets_f + (1.0 - self.alpha) * (1.0 - targets_f)
        loss = alpha_t * ((1.0 - p_t) ** self.gamma) * bce
        return loss.mean()


class SAMLoss(nn.Module):
    """Combined segmentation loss for SAM / SAM 2 fine-tuning.

    Combines Focal loss, Dice loss, optional BCE loss, and optional MSE loss on
    the model's predicted IoU head.

    Args:
        focal_weight: Weight on :class:`FocalLoss`. Defaults to 20.0 (matching
            the SAM paper's 20:1 focal-to-dice ratio).
        dice_weight: Weight on :class:`DiceLoss`. Defaults to 1.0.
        bce_weight: Optional additional weight on standard BCE-with-logits.
            Defaults to 0.0.
        iou_weight: Weight on MSE loss between predicted IoU scores and actual
            batch IoU. Defaults to 1.0.
        focal_alpha: Alpha parameter for :class:`FocalLoss`. Defaults to 0.25.
        focal_gamma: Gamma parameter for :class:`FocalLoss`. Defaults to 2.0.
    """

    def __init__(
        self,
        focal_weight: float = 20.0,
        dice_weight: float = 1.0,
        bce_weight: float = 0.0,
        iou_weight: float = 1.0,
        focal_alpha: float = 0.25,
        focal_gamma: float = 2.0,
    ) -> None:
        super().__init__()
        self.focal_weight = focal_weight
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.iou_weight = iou_weight
        self.focal = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.dice = DiceLoss()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        iou_predictions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        logits_f = logits.float()
        targets_f = targets.float()
        if targets_f.ndim == logits_f.ndim - 1:
            targets_f = targets_f.unsqueeze(1)
        if targets_f.shape != logits_f.shape:
            if targets_f.shape[0] == 1 and logits_f.shape[0] > 1:
                targets_f = targets_f.expand_as(logits_f)
            else:
                raise ValueError(
                    f"Target shape {tuple(targets_f.shape)} does not match "
                    f"logits shape {tuple(logits_f.shape)}."
                )
        loss = logits_f.new_tensor(0.0)

        if self.focal_weight > 0:
            loss = loss + self.focal_weight * self.focal(logits_f, targets_f)
        if self.dice_weight > 0:
            loss = loss + self.dice_weight * self.dice(logits_f, targets_f)
        if self.bce_weight > 0:
            loss = loss + self.bce_weight * F.binary_cross_entropy_with_logits(
                logits_f, targets_f
            )
        if self.iou_weight > 0 and iou_predictions is not None:
            with torch.no_grad():
                preds = (logits_f > 0.0).float()
                inter = (preds * targets_f).flatten(1).sum(dim=1)
                union = (preds + targets_f - preds * targets_f).flatten(1).sum(dim=1)
                actual_iou = torch.where(
                    union > 0, inter / union.clamp(min=1e-6), torch.ones_like(union)
                )
            pred_iou = iou_predictions.float().reshape(-1)
            if pred_iou.shape != actual_iou.shape:
                raise ValueError(
                    f"iou_predictions count ({pred_iou.numel()}) does not match "
                    f"mask batch size ({actual_iou.numel()})."
                )
            loss = loss + self.iou_weight * F.mse_loss(pred_iou, actual_iou)

        return loss


@torch.no_grad()
def compute_segmentation_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute binary segmentation metrics (IoU, Dice, Precision, Recall).

    Args:
        logits: Predicted mask logits tensor of shape ``(B, 1, H, W)`` or
            ``(B, H, W)``.
        targets: Binary ground-truth mask tensor of matching shape.
        threshold: Probability threshold after sigmoid. Defaults to 0.5.

    Returns:
        dict: Dictionary with keys ``"iou"``, ``"dice"``, ``"precision"``, and
        ``"recall"``.
    """
    probs = torch.sigmoid(logits.float())
    preds = (probs >= threshold).float().reshape(-1)
    targs = (targets.float() > 0.5).float().reshape(-1)

    tp = float((preds * targs).sum().item())
    fp = float((preds * (1.0 - targs)).sum().item())
    fn = float(((1.0 - preds) * targs).sum().item())

    eps = 1e-7
    if tp + fp + fn == 0:
        return {"iou": 1.0, "dice": 1.0, "precision": 1.0, "recall": 1.0}

    iou = tp / (tp + fp + fn + eps)
    dice = (2.0 * tp) / (2.0 * tp + fp + fn + eps)
    precision = tp / (tp + fp + eps) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn + eps) if (tp + fn) > 0 else 0.0
    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
    }


# ---------------------------------------------------------------------------
# Pure-PyTorch LoRA adapters (mergeable back to standard checkpoints)
# ---------------------------------------------------------------------------


class LoRALinear(nn.Module):
    """Low-Rank Adaptation (LoRA) wrapper around an ``nn.Linear`` layer.

    Keeps the base linear layer frozen while learning low-rank matrices
    ``lora_A`` and ``lora_B``. Calling :meth:`merge` folds the learned update
    back into a standard ``nn.Linear`` layer with zero inference overhead.

    Args:
        base_layer: The existing ``nn.Linear`` layer to adapt.
        rank: Rank of the low-rank decomposition. Defaults to 4.
        alpha: LoRA scaling factor (effective scale is ``alpha / rank``).
            Defaults to 8.0.
        dropout: Optional dropout applied before ``lora_A``. Defaults to 0.0.
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 4,
        alpha: float = 8.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}.")

        self.base = base_layer
        for param in self.base.parameters():
            param.requires_grad = False

        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Linear(
            base_layer.in_features, rank, bias=False, device=device, dtype=dtype
        )
        self.lora_B = nn.Linear(
            rank, base_layer.out_features, bias=False, device=device, dtype=dtype
        )
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.lora_B(self.lora_A(self.dropout(x))) * self.scaling
        return base_out + lora_out

    def merged_weight(self) -> torch.Tensor:
        """Compute the merged ``(out_features, in_features)`` weight tensor."""
        delta = (self.lora_B.weight @ self.lora_A.weight) * self.scaling
        return self.base.weight.detach() + delta.detach().to(self.base.weight.dtype)

    def merge(self) -> nn.Linear:
        """Return a standard ``nn.Linear`` with LoRA weights folded in."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        with torch.no_grad():
            merged.weight.copy_(self.merged_weight())
            if self.base.bias is not None and merged.bias is not None:
                merged.bias.copy_(self.base.bias.detach())
        return merged


def inject_lora(
    module: nn.Module,
    rank: int = 4,
    alpha: float = 8.0,
    dropout: float = 0.0,
    target_names: Sequence[str] = ("qkv", "proj"),
) -> int:
    """Replace matching ``nn.Linear`` submodules in-place with :class:`LoRALinear`.

    Args:
        module: Target PyTorch module (e.g., SAM's ``image_encoder``).
        rank: LoRA rank. Defaults to 4.
        alpha: LoRA scaling factor. Defaults to 8.0.
        dropout: LoRA dropout probability. Defaults to 0.0.
        target_names: Attribute names of ``nn.Linear`` layers to wrap. Defaults
            to ``("qkv", "proj")``, matching attention projections in both SAM 1
            (ViT) and SAM 2 (Hiera).

    Returns:
        int: Number of ``nn.Linear`` layers wrapped with LoRA.
    """
    target_set = set(target_names)
    replaced = 0

    for _, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in target_set and isinstance(child, nn.Linear):
                setattr(
                    parent,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1

    return replaced


def merge_lora(module: nn.Module) -> int:
    """Fold all :class:`LoRALinear` layers back into ``nn.Linear`` in-place.

    Args:
        module: PyTorch module containing :class:`LoRALinear` submodules.

    Returns:
        int: Number of LoRA layers merged.
    """
    merged_count = 0
    for _, parent in list(module.named_modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                setattr(parent, child_name, child.merge())
                merged_count += 1
    return merged_count


def get_merged_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Export a standard state_dict with any LoRA updates folded into base weights.

    Unlike :func:`merge_lora`, this does **not** modify the live model in place,
    so training can continue seamlessly after saving a checkpoint.

    Args:
        model: PyTorch model (with or without :class:`LoRALinear` layers).

    Returns:
        dict: State dictionary using standard ``nn.Linear`` parameter keys,
        compatible with ``SamGeo`` and ``SamGeo2`` checkpoint loading.
    """
    lora_modules: Dict[str, LoRALinear] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    if not lora_modules:
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    raw_sd = model.state_dict()
    merged_sd: Dict[str, torch.Tensor] = {}
    lora_prefixes = tuple(f"{name}." for name in lora_modules)

    for key, tensor in raw_sd.items():
        if key.startswith(lora_prefixes):
            continue
        merged_sd[key] = tensor.detach().cpu()

    for name, lora_mod in lora_modules.items():
        merged_sd[f"{name}.weight"] = lora_mod.merged_weight().cpu()
        if lora_mod.base.bias is not None:
            merged_sd[f"{name}.bias"] = lora_mod.base.bias.detach().cpu()

    return merged_sd


# ---------------------------------------------------------------------------
# SAM 3 instance extraction, matching & box loss helpers
# ---------------------------------------------------------------------------


def _extract_instances_from_mask(
    mask: np.ndarray,
    max_instances: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extract all foreground instance masks and normalized XYXY boxes.

    Args:
        mask: 2D numpy mask array (binary or integer instance IDs where 0 is
            background). If only one non-zero value is present, connected
            components are used to separate individual objects.
        max_instances: Optional cap on the number of instances returned per
            tile. When exceeded, keeps the largest instances by pixel area.

    Returns:
        Tuple of ``(instance_masks, instance_boxes)`` where
        ``instance_masks`` has shape ``(M, H, W)`` ``torch.bool`` and
        ``instance_boxes`` has shape ``(M, 4)`` float32 normalized to ``[0, 1]``
        in ``[x0, y0, x1, y1]`` format.
    """
    h, w = mask.shape[:2]
    unique_ids = np.unique(mask)
    fg_ids = unique_ids[unique_ids > 0]

    if len(fg_ids) == 0:
        return (
            torch.zeros((0, h, w), dtype=torch.bool),
            torch.zeros((0, 4), dtype=torch.float32),
        )

    if len(fg_ids) == 1:
        num_labels, cc_mask = cv2.connectedComponents((mask > 0).astype(np.uint8))
        working_mask = cc_mask
        inst_ids = list(range(1, num_labels))
    else:
        working_mask = mask
        inst_ids = fg_ids.tolist()

    entries: List[Tuple[int, np.ndarray, List[float]]] = []
    for inst_id in inst_ids:
        inst = working_mask == inst_id
        ys, xs = np.where(inst)
        area = len(xs)
        if area == 0:
            continue
        x0 = float(xs.min()) / float(max(1, w))
        y0 = float(ys.min()) / float(max(1, h))
        x1 = float(xs.max() + 1) / float(max(1, w))
        y1 = float(ys.max() + 1) / float(max(1, h))
        entries.append((area, inst, [x0, y0, min(1.0, x1), min(1.0, y1)]))

    if not entries:
        return (
            torch.zeros((0, h, w), dtype=torch.bool),
            torch.zeros((0, 4), dtype=torch.float32),
        )

    if max_instances is not None:
        if max_instances < 0:
            raise ValueError(
                f"max_instances must be non-negative, got {max_instances}."
            )
        if max_instances == 0:
            return (
                torch.zeros((0, h, w), dtype=torch.bool),
                torch.zeros((0, 4), dtype=torch.float32),
            )
        if len(entries) > max_instances:
            entries.sort(key=lambda item: item[0], reverse=True)
            entries = entries[:max_instances]

    masks_list = [e[1] for e in entries]
    boxes_list = [e[2] for e in entries]
    return (
        torch.from_numpy(np.stack(masks_list, axis=0)).bool(),
        torch.tensor(boxes_list, dtype=torch.float32),
    )


def _generalized_box_iou_loss(
    pred_boxes: torch.Tensor, target_boxes: torch.Tensor
) -> torch.Tensor:
    """Compute mean ``1 - GIoU`` loss for aligned XYXY boxes in ``[0, 1]``."""
    p_x0 = torch.minimum(pred_boxes[:, 0], pred_boxes[:, 2])
    p_y0 = torch.minimum(pred_boxes[:, 1], pred_boxes[:, 3])
    p_x1 = torch.maximum(pred_boxes[:, 0], pred_boxes[:, 2])
    p_y1 = torch.maximum(pred_boxes[:, 1], pred_boxes[:, 3])

    t_x0, t_y0, t_x1, t_y1 = (
        target_boxes[:, 0],
        target_boxes[:, 1],
        target_boxes[:, 2],
        target_boxes[:, 3],
    )

    inter_x0 = torch.maximum(p_x0, t_x0)
    inter_y0 = torch.maximum(p_y0, t_y0)
    inter_x1 = torch.minimum(p_x1, t_x1)
    inter_y1 = torch.minimum(p_y1, t_y1)
    inter = (inter_x1 - inter_x0).clamp(min=0.0) * (inter_y1 - inter_y0).clamp(min=0.0)

    area_p = (p_x1 - p_x0).clamp(min=0.0) * (p_y1 - p_y0).clamp(min=0.0)
    area_t = (t_x1 - t_x0).clamp(min=0.0) * (t_y1 - t_y0).clamp(min=0.0)
    union = (area_p + area_t - inter).clamp(min=1e-6)
    iou = inter / union

    enc_x0 = torch.minimum(p_x0, t_x0)
    enc_y0 = torch.minimum(p_y0, t_y0)
    enc_x1 = torch.maximum(p_x1, t_x1)
    enc_y1 = torch.maximum(p_y1, t_y1)
    enc_area = (
        (enc_x1 - enc_x0).clamp(min=0.0) * (enc_y1 - enc_y0).clamp(min=0.0)
    ).clamp(min=1e-6)

    giou = iou - (enc_area - union) / enc_area
    return (1.0 - giou).mean()


@torch.no_grad()
def _match_queries_to_targets(
    pred_logits: torch.Tensor,
    pred_boxes: torch.Tensor,
    pred_masks: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_masks_small: torch.Tensor,
) -> Tuple[List[int], List[int]]:
    """Match DETR object queries to ground-truth instances via Hungarian assignment."""
    q_count = pred_logits.shape[0]
    m_count = gt_boxes.shape[0]
    if m_count == 0 or q_count == 0:
        return [], []

    probs = pred_logits.float().sigmoid()  # (Q,)
    cost_class = -probs.unsqueeze(1).expand(q_count, m_count)
    cost_bbox = torch.cdist(pred_boxes.float(), gt_boxes.float(), p=1)  # (Q, M)

    pm = pred_masks.float().sigmoid().flatten(1)  # (Q, HW)
    gm = gt_masks_small.float().flatten(1)  # (M, HW)
    inter = pm @ gm.t()  # (Q, M)
    denom = pm.sum(dim=1, keepdim=True) + gm.sum(dim=1).unsqueeze(0)
    cost_dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)

    total_cost = (cost_class + 5.0 * cost_bbox + 2.0 * cost_dice).detach().cpu().numpy()
    total_cost = np.nan_to_num(total_cost, nan=1e4, posinf=1e4, neginf=-1e4)

    try:
        from scipy.optimize import linear_sum_assignment

        q_ind, m_ind = linear_sum_assignment(total_cost)
        return q_ind.tolist(), m_ind.tolist()
    except ImportError:
        # Pure-NumPy greedy fallback when scipy is unavailable
        used_q: set[int] = set()
        q_out: List[int] = []
        m_out: List[int] = []
        for m_idx in range(m_count):
            col = total_cost[:, m_idx]
            for q_idx in np.argsort(col):
                q_int = int(q_idx)
                if q_int not in used_q:
                    used_q.add(q_int)
                    q_out.append(q_int)
                    m_out.append(m_idx)
                    break
        return q_out, m_out


# ---------------------------------------------------------------------------
# SamGeoFinetuner (SAM 1, SAM 2 & SAM 3)
# ---------------------------------------------------------------------------


def _resize_longest_side_shape(
    orig_h: int, orig_w: int, target_length: int
) -> Tuple[int, int]:
    """Compute aspect-ratio-preserving ``(new_h, new_w)`` for ``target_length``."""
    scale = target_length / float(max(orig_h, orig_w))
    new_h = int(orig_h * scale + 0.5)
    new_w = int(orig_w * scale + 0.5)
    return max(1, new_h), max(1, new_w)


class SamGeoFinetuner:
    """Fine-tune SAM 1 (``SamGeo``), SAM 2 (``SamGeo2``), or SAM 3 (``SamGeo3``).

    Supports mask-decoder fine-tuning, prompt-encoder adaptation, full
    fine-tuning, and low-rank adaptation (LoRA) of the image encoder. Exported
    checkpoints use native SAM / SAM 2 / Hugging Face SAM 3 formats so they can
    be loaded directly into :class:`samgeo.SamGeo`, :class:`samgeo.SamGeo2`, or
    :class:`samgeo.SamGeo3` (``backend="transformers"``) for geospatial
    inference.

    Args:
        model_version: ``"sam"`` (SAM 1), ``"sam2"`` (SAM 2), or ``"sam3"``
            (SAM 3 Transformers backend). Defaults to ``"sam"``.
        model_type: Model identifier. For SAM 1: ``"vit_b"``, ``"vit_l"``, or
            ``"vit_h"``. For SAM 2: ``"sam2-hiera-tiny"``,
            ``"sam2-hiera-small"``, ``"sam2-hiera-base-plus"``, or
            ``"sam2-hiera-large"``. For SAM 3: ``"facebook/sam3"`` or a local
            Hugging Face checkpoint directory. Defaults to ``"vit_b"`` for
            SAM 1, ``"sam2-hiera-tiny"`` for SAM 2, and ``"facebook/sam3"``
            for SAM 3 when None.
        checkpoint: Optional path to a local checkpoint file (SAM 1 / SAM 2) or
            Hugging Face model directory (SAM 3) to initialize from. If None,
            downloads the official pretrained weights.
        checkpoint_dir: Optional directory for caching downloaded SAM 1
            checkpoints.
        device: Computation device (``"cuda"``, ``"cpu"``, ``"mps"``). If None,
            automatically selects CUDA when available.
        freeze_image_encoder: Freeze the image/vision encoder weights. Defaults
            to True.
        freeze_prompt_encoder: Freeze the prompt/text/geometry encoder weights.
            Defaults to True.
        freeze_mask_decoder: Freeze the mask decoder (and DETR/scoring heads
            for SAM 3). Defaults to False.
        use_lora: Inject LoRA adapters into image/vision encoder attention
            projections. Can be combined with ``freeze_image_encoder=True`` to
            train only the LoRA adapters and decoder heads. Defaults to False.
        lora_rank: Rank for LoRA adapters when ``use_lora=True``. Defaults to 4.
        lora_alpha: Scaling alpha for LoRA adapters. Defaults to 8.0.
        lora_dropout: Dropout rate for LoRA adapters. Defaults to 0.0.
        lora_targets: Linear layer attribute names in the image encoder to wrap
            with LoRA. When None, defaults to ``("qkv", "proj")`` for SAM 1 /
            SAM 2 and ``("q_proj", "k_proj", "v_proj", "o_proj")`` for SAM 3.
        multimask_output: For SAM 1 / SAM 2, whether the mask decoder predicts
            3 candidate masks per prompt (True) or a single mask (False).
            Defaults to False.
        text_prompt: Default text concept prompt used for SAM 3 fine-tuning
            when a dataset sample does not supply ``"text_prompt"``. Defaults
            to ``"object"``.
        sam3_score_threshold: Confidence threshold used when aggregating SAM 3
            instance queries for validation IoU/Dice metrics. Defaults to 0.3.
        loss_fn: Optional custom loss module with signature
            ``loss_fn(logits, targets, iou_predictions=...)`` or
            ``loss_fn(logits, targets)``. Defaults to :class:`SAMLoss`.
        model: Optional pre-instantiated SAM 1, SAM 2, or SAM 3 ``nn.Module``
            (useful for custom architectures or testing).
        processor: Optional pre-instantiated ``Sam3Processor`` when passing a
            custom SAM 3 ``model``.
    """

    def __init__(
        self,
        model_version: str = "sam",
        model_type: Optional[str] = None,
        checkpoint: Optional[str] = None,
        checkpoint_dir: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
        freeze_image_encoder: bool = True,
        freeze_prompt_encoder: bool = True,
        freeze_mask_decoder: bool = False,
        use_lora: bool = False,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
        lora_dropout: float = 0.0,
        lora_targets: Optional[Sequence[str]] = None,
        multimask_output: bool = False,
        text_prompt: str = "object",
        sam3_score_threshold: float = 0.3,
        loss_fn: Optional[nn.Module] = None,
        model: Optional[nn.Module] = None,
        processor: Optional[Any] = None,
    ) -> None:
        model_version = model_version.lower()
        if model_version not in ("sam", "sam2", "sam3"):
            raise ValueError(
                "model_version must be 'sam', 'sam2', or 'sam3', "
                f"got '{model_version}'."
            )
        self.model_version = model_version

        if model_type is None:
            if model_version == "sam":
                model_type = "vit_b"
            elif model_version == "sam2":
                model_type = "sam2-hiera-tiny"
            else:
                model_type = "facebook/sam3"
        self.model_type = model_type

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.checkpoint = checkpoint
        self.checkpoint_dir = checkpoint_dir
        self.freeze_image_encoder = freeze_image_encoder
        self.freeze_prompt_encoder = freeze_prompt_encoder
        self.freeze_mask_decoder = freeze_mask_decoder
        self.use_lora = use_lora
        self.lora_rank = lora_rank
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        if lora_targets is None:
            self.lora_targets: Tuple[str, ...] = (
                ("q_proj", "k_proj", "v_proj", "o_proj")
                if model_version == "sam3"
                else ("qkv", "proj")
            )
        else:
            self.lora_targets = tuple(lora_targets)
        self.multimask_output = multimask_output
        self.text_prompt = text_prompt
        self.sam3_score_threshold = sam3_score_threshold
        self.loss_fn = loss_fn if loss_fn is not None else SAMLoss()
        self.processor = processor

        if model is not None:
            self.model = model
        elif model_version == "sam":
            self.model = self._build_sam1(model_type, checkpoint, checkpoint_dir)
        elif model_version == "sam2":
            self.model = self._build_sam2(model_type, checkpoint)
        else:
            self.model, self.processor = self._build_sam3(model_type, checkpoint)

        self.model.to(self.device)
        self._configure_trainable_parameters()

    def _build_sam1(
        self,
        model_type: str,
        checkpoint: Optional[str],
        checkpoint_dir: Optional[str],
    ) -> nn.Module:
        from segment_anything import sam_model_registry

        if model_type not in sam_model_registry:
            raise ValueError(
                f"Unknown SAM model_type '{model_type}'. "
                f"Choose from {list(sam_model_registry.keys())}."
            )
        if checkpoint is None:
            checkpoint = common.download_checkpoint(
                model_type, checkpoint_dir, hq=False
            )
        elif not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        self.checkpoint = checkpoint
        return sam_model_registry[model_type](checkpoint=checkpoint)

    def _build_sam2(
        self,
        model_id: str,
        checkpoint: Optional[str],
    ) -> nn.Module:
        try:
            from sam2.build_sam import (
                HF_MODEL_ID_TO_FILENAMES,
                build_sam2,
                build_sam2_hf,
            )
        except ImportError as e:
            raise ImportError(
                "To fine-tune SAM 2, install it with:\n"
                "\tpip install segment-geospatial[samgeo2]"
            ) from e

        full_id = (
            model_id if model_id.startswith("facebook/") else f"facebook/{model_id}"
        )
        self.model_type = full_id

        if full_id not in HF_MODEL_ID_TO_FILENAMES:
            raise ValueError(
                f"Unknown SAM 2 model_type '{model_id}'. "
                f"Choose from {list(HF_MODEL_ID_TO_FILENAMES.keys())}."
            )

        if checkpoint is not None:
            if not os.path.exists(checkpoint):
                raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
            config_name = HF_MODEL_ID_TO_FILENAMES[full_id][0]
            return build_sam2(
                config_file=config_name,
                ckpt_path=checkpoint,
                device=str(self.device),
                mode="train",
            )
        return build_sam2_hf(full_id, device=str(self.device), mode="train")

    def _build_sam3(
        self,
        model_id: str,
        checkpoint: Optional[str],
    ) -> Tuple[nn.Module, Any]:
        try:
            from transformers import Sam3Model, Sam3Processor
        except ImportError as e:
            raise ImportError(
                "To fine-tune SAM 3, install transformers with SAM 3 support:\n"
                "\tpip install segment-geospatial[samgeo3]"
            ) from e

        source = checkpoint if checkpoint is not None else model_id
        if checkpoint is not None and not os.path.exists(checkpoint):
            raise FileNotFoundError(f"Checkpoint path not found: {checkpoint}")
        model = Sam3Model.from_pretrained(source)
        processor = Sam3Processor.from_pretrained(source)
        return model, processor

    def _get_component_groups(
        self,
    ) -> Tuple[List[nn.Module], List[nn.Module], List[nn.Module]]:
        """Return ``(image_encoders, prompt_encoders, mask_decoders)`` lists."""
        if self.model_version == "sam":
            return (
                [self.model.image_encoder],
                [self.model.prompt_encoder],
                [self.model.mask_decoder],
            )
        if self.model_version == "sam2":
            return (
                [self.model.image_encoder],
                [self.model.sam_prompt_encoder],
                [self.model.sam_mask_decoder],
            )
        # SAM 3 (Transformers Sam3Model)
        img_mods = [self.model.vision_encoder]
        prompt_mods = [
            mod
            for attr in ("text_encoder", "text_projection", "geometry_encoder")
            if (mod := getattr(self.model, attr, None)) is not None
        ]
        dec_mods = [
            mod
            for attr in (
                "detr_encoder",
                "detr_decoder",
                "mask_decoder",
                "dot_product_scoring",
            )
            if (mod := getattr(self.model, attr, None)) is not None
        ]
        return img_mods, prompt_mods, dec_mods

    def _configure_trainable_parameters(self) -> None:
        img_mods, prompt_mods, dec_mods = self._get_component_groups()

        # Freeze all parameters first.
        for param in self.model.parameters():
            param.requires_grad = False

        if not self.freeze_image_encoder:
            for mod in img_mods:
                for param in mod.parameters():
                    param.requires_grad = True
        if not self.freeze_prompt_encoder:
            for mod in prompt_mods:
                for param in mod.parameters():
                    param.requires_grad = True
        if not self.freeze_mask_decoder:
            for mod in dec_mods:
                for param in mod.parameters():
                    param.requires_grad = True

        self.lora_layer_count = 0
        if self.use_lora:
            for mod in img_mods:
                self.lora_layer_count += inject_lora(
                    mod,
                    rank=self.lora_rank,
                    alpha=self.lora_alpha,
                    dropout=self.lora_dropout,
                    target_names=self.lora_targets,
                )
            logger.info(
                "Injected LoRA (rank=%d, alpha=%.1f) into %d image encoder layers.",
                self.lora_rank,
                self.lora_alpha,
                self.lora_layer_count,
            )

    def trainable_parameters(self) -> Tuple[int, int]:
        """Return ``(trainable_param_count, total_param_count)``."""
        total = sum(p.numel() for p in self.model.parameters())
        trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return trainable, total

    def _image_encoder_requires_grad(self) -> bool:
        img_mods, _, _ = self._get_component_groups()
        return any(p.requires_grad for m in img_mods for p in m.parameters())

    def _prompt_encoder_requires_grad(self) -> bool:
        _, prompt_mods, _ = self._get_component_groups()
        return any(p.requires_grad for m in prompt_mods for p in m.parameters())

    def _set_train_eval_modes(self, training: bool) -> None:
        if not training:
            self.model.eval()
            return
        self.model.eval()
        img_mods, prompt_mods, dec_mods = self._get_component_groups()
        for mod in img_mods + prompt_mods + dec_mods:
            if any(p.requires_grad for p in mod.parameters()):
                mod.train()

    def _forward_sam1(
        self, batch: List[Dict[str, Any]]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        img_size = int(self.model.image_encoder.img_size)
        preprocessed_images: List[torch.Tensor] = []
        resized_sizes: List[Tuple[int, int]] = []
        orig_sizes: List[Tuple[int, int]] = []
        targets: List[torch.Tensor] = []

        for sample in batch:
            img = sample["image"].to(self.device, non_blocking=True)
            orig_h, orig_w = int(img.shape[-2]), int(img.shape[-1])
            new_h, new_w = _resize_longest_side_shape(orig_h, orig_w, img_size)
            if (new_h, new_w) != (orig_h, orig_w):
                img_resized = F.interpolate(
                    img.unsqueeze(0),
                    size=(new_h, new_w),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                img_resized = img
            preprocessed_images.append(self.model.preprocess(img_resized))
            resized_sizes.append((new_h, new_w))
            orig_sizes.append((orig_h, orig_w))
            targets.append(
                sample["mask"].unsqueeze(0).to(self.device, non_blocking=True)
            )

        input_tensor = torch.stack(preprocessed_images, dim=0)

        if self._image_encoder_requires_grad() and torch.is_grad_enabled():
            image_embeddings = self.model.image_encoder(input_tensor)
        else:
            with torch.no_grad():
                image_embeddings = self.model.image_encoder(input_tensor)

        pred_logits_list: List[torch.Tensor] = []
        iou_preds_list: List[torch.Tensor] = []

        for idx, sample in enumerate(batch):
            orig_h, orig_w = orig_sizes[idx]
            new_h, new_w = resized_sizes[idx]
            scale_x = new_w / float(orig_w)
            scale_y = new_h / float(orig_h)

            boxes = sample.get("boxes")
            if boxes is not None:
                boxes = boxes.to(self.device, dtype=torch.float32).clone()
                if boxes.ndim == 1:
                    boxes = boxes.unsqueeze(0)
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y

            points = None
            if "point_coords" in sample and "point_labels" in sample:
                coords = (
                    sample["point_coords"].to(self.device, dtype=torch.float32).clone()
                )
                labels = sample["point_labels"].to(self.device, dtype=torch.long)
                if coords.ndim == 2:
                    coords = coords.unsqueeze(0)
                    labels = labels.unsqueeze(0)
                coords[..., 0] *= scale_x
                coords[..., 1] *= scale_y
                points = (coords, labels)

            if self._prompt_encoder_requires_grad() and torch.is_grad_enabled():
                sparse_emb, dense_emb = self.model.prompt_encoder(
                    points=points, boxes=boxes, masks=None
                )
            else:
                with torch.no_grad():
                    sparse_emb, dense_emb = self.model.prompt_encoder(
                        points=points, boxes=boxes, masks=None
                    )

            low_res_masks, iou_preds = self.model.mask_decoder(
                image_embeddings=image_embeddings[idx : idx + 1],
                image_pe=self.model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=self.multimask_output,
            )

            upscaled = self.model.postprocess_masks(
                low_res_masks,
                input_size=(new_h, new_w),
                original_size=(orig_h, orig_w),
            )
            if self.multimask_output and upscaled.shape[1] > 1:
                best_idx = torch.argmax(iou_preds, dim=1)
                batch_range = torch.arange(upscaled.shape[0], device=upscaled.device)
                upscaled = upscaled[batch_range, best_idx].unsqueeze(1)
                iou_preds = iou_preds[batch_range, best_idx].unsqueeze(1)

            pred_logits_list.append(upscaled)
            iou_preds_list.append(iou_preds)

        return pred_logits_list, iou_preds_list, targets

    def _forward_sam2(
        self, batch: List[Dict[str, Any]]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
        img_size = int(getattr(self.model, "image_size", 1024))
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(3, 1, 1)

        preprocessed_images: List[torch.Tensor] = []
        orig_sizes: List[Tuple[int, int]] = []
        targets: List[torch.Tensor] = []

        for sample in batch:
            img = sample["image"].to(
                self.device, dtype=torch.float32, non_blocking=True
            )
            orig_h, orig_w = int(img.shape[-2]), int(img.shape[-1])
            if (orig_h, orig_w) != (img_size, img_size):
                img_resized = F.interpolate(
                    img.unsqueeze(0),
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
            else:
                img_resized = img
            img_norm = (img_resized / 255.0 - mean) / std
            preprocessed_images.append(img_norm)
            orig_sizes.append((orig_h, orig_w))
            targets.append(
                sample["mask"].unsqueeze(0).to(self.device, non_blocking=True)
            )

        input_tensor = torch.stack(preprocessed_images, dim=0)
        batch_size = input_tensor.shape[0]

        if self._image_encoder_requires_grad() and torch.is_grad_enabled():
            backbone_out = self.model.forward_image(input_tensor)
        elif getattr(self.model, "use_high_res_features_in_sam", False):
            # Keep sam_mask_decoder.conv_s0 / conv_s1 outside no_grad so those
            # trainable decoder projections still receive gradients when the
            # image encoder itself is frozen.
            with torch.no_grad():
                backbone_out = self.model.image_encoder(input_tensor)
            backbone_out = backbone_out.copy()
            backbone_fpn = list(backbone_out["backbone_fpn"])
            backbone_fpn[0] = self.model.sam_mask_decoder.conv_s0(backbone_fpn[0])
            backbone_fpn[1] = self.model.sam_mask_decoder.conv_s1(backbone_fpn[1])
            backbone_out["backbone_fpn"] = backbone_fpn
        else:
            with torch.no_grad():
                backbone_out = self.model.forward_image(input_tensor)

        _, vision_feats, _, feat_sizes = self.model._prepare_backbone_features(
            backbone_out
        )
        if getattr(self.model, "directly_add_no_mem_embed", False):
            vision_feats[-1] = vision_feats[-1] + self.model.no_mem_embed
        feats = [
            feat.permute(1, 2, 0).view(batch_size, -1, *feat_size)
            for feat, feat_size in zip(
                vision_feats[::-1], feat_sizes[::-1], strict=False
            )
        ][::-1]
        image_embed, high_res_feats = feats[-1], feats[:-1]

        pred_logits_list: List[torch.Tensor] = []
        iou_preds_list: List[torch.Tensor] = []

        for idx, sample in enumerate(batch):
            orig_h, orig_w = orig_sizes[idx]
            scale_x = img_size / float(orig_w)
            scale_y = img_size / float(orig_h)

            concat_points = None
            if "point_coords" in sample and "point_labels" in sample:
                coords = (
                    sample["point_coords"].to(self.device, dtype=torch.float32).clone()
                )
                labels = sample["point_labels"].to(self.device, dtype=torch.int)
                if coords.ndim == 2:
                    coords = coords.unsqueeze(0)
                    labels = labels.unsqueeze(0)
                coords[..., 0] *= scale_x
                coords[..., 1] *= scale_y
                concat_points = (coords, labels)

            boxes = sample.get("boxes")
            if boxes is not None:
                boxes = boxes.to(self.device, dtype=torch.float32).clone()
                if boxes.ndim == 1:
                    boxes = boxes.unsqueeze(0)
                boxes[:, [0, 2]] *= scale_x
                boxes[:, [1, 3]] *= scale_y
                box_coords = boxes.reshape(-1, 2, 2)
                box_labels = torch.tensor(
                    [[2, 3]], dtype=torch.int, device=self.device
                ).repeat(box_coords.shape[0], 1)
                if concat_points is not None:
                    concat_points = (
                        torch.cat([box_coords, concat_points[0]], dim=1),
                        torch.cat([box_labels, concat_points[1]], dim=1),
                    )
                else:
                    concat_points = (box_coords, box_labels)

            if self._prompt_encoder_requires_grad() and torch.is_grad_enabled():
                sparse_emb, dense_emb = self.model.sam_prompt_encoder(
                    points=concat_points, boxes=None, masks=None
                )
            else:
                with torch.no_grad():
                    sparse_emb, dense_emb = self.model.sam_prompt_encoder(
                        points=concat_points, boxes=None, masks=None
                    )

            sample_high_res = (
                [feat_level[idx : idx + 1] for feat_level in high_res_feats]
                if high_res_feats
                else None
            )
            repeat_image = sparse_emb.shape[0] > 1

            low_res_masks, iou_preds, _, _ = self.model.sam_mask_decoder(
                image_embeddings=image_embed[idx : idx + 1],
                image_pe=self.model.sam_prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse_emb,
                dense_prompt_embeddings=dense_emb,
                multimask_output=self.multimask_output,
                repeat_image=repeat_image,
                high_res_features=sample_high_res,
            )

            upscaled = F.interpolate(
                low_res_masks.float(),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            if self.multimask_output and upscaled.shape[1] > 1:
                best_idx = torch.argmax(iou_preds, dim=1)
                batch_range = torch.arange(upscaled.shape[0], device=upscaled.device)
                upscaled = upscaled[batch_range, best_idx].unsqueeze(1)
                iou_preds = iou_preds[batch_range, best_idx].unsqueeze(1)

            pred_logits_list.append(upscaled)
            iou_preds_list.append(iou_preds)

        return pred_logits_list, iou_preds_list, targets

    def _forward_and_loss_sam3(
        self, batch: List[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        from PIL import Image as PILImage

        pil_images: List[Any] = []
        texts: List[str] = []
        orig_sizes: List[Tuple[int, int]] = []
        targets: List[torch.Tensor] = []

        for sample in batch:
            img = sample["image"]
            orig_h, orig_w = int(img.shape[-2]), int(img.shape[-1])
            orig_sizes.append((orig_h, orig_w))
            img_uint8 = img.detach().cpu().clamp(0, 255).byte().permute(1, 2, 0).numpy()
            pil_images.append(PILImage.fromarray(img_uint8))
            texts.append(str(sample.get("text_prompt", self.text_prompt)))
            targets.append(
                sample["mask"].unsqueeze(0).to(self.device, non_blocking=True)
            )

        if self.processor is not None:
            proc_inputs = self.processor(
                images=pil_images, text=texts, return_tensors="pt"
            )
            pixel_values = proc_inputs["pixel_values"].to(self.device)
            input_ids = proc_inputs["input_ids"].to(self.device)
            attention_mask = proc_inputs["attention_mask"].to(self.device)
        else:
            img_size = int(getattr(self.model, "image_size", 64))
            resized = [
                F.interpolate(
                    s["image"].to(self.device, dtype=torch.float32).unsqueeze(0)
                    / 255.0,
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                for s in batch
            ]
            pixel_values = torch.stack(resized, dim=0)
            input_ids = torch.ones(
                (len(batch), 4), dtype=torch.long, device=self.device
            )
            attention_mask = torch.ones(
                (len(batch), 4), dtype=torch.long, device=self.device
            )

        # Avoid storing activation graphs for frozen large encoders
        forward_kwargs: Dict[str, Any] = {"attention_mask": attention_mask}
        if not self._image_encoder_requires_grad() and hasattr(
            self.model, "vision_encoder"
        ):
            with torch.no_grad():
                forward_kwargs["vision_embeds"] = self.model.vision_encoder(
                    pixel_values
                )
        else:
            forward_kwargs["pixel_values"] = pixel_values

        if not self._prompt_encoder_requires_grad() and hasattr(
            self.model, "get_text_features"
        ):
            with torch.no_grad():
                forward_kwargs["text_embeds"] = self.model.get_text_features(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=True,
                )
        else:
            forward_kwargs["input_ids"] = input_ids

        outputs = self.model(**forward_kwargs)

        focal_loss_fn = FocalLoss()
        dice_loss_fn = DiceLoss()
        sample_losses: List[torch.Tensor] = []
        eval_preds: List[torch.Tensor] = []

        for idx, sample in enumerate(batch):
            orig_h, orig_w = orig_sizes[idx]
            target_union = targets[idx]  # (1, 1, H, W)
            pred_logits_q = outputs.pred_logits[idx].float()  # (Q,)
            pred_boxes_q = outputs.pred_boxes[idx].float()  # (Q, 4)
            pred_masks_q = outputs.pred_masks[idx].float()  # (Q, mh, mw)
            presence_logit = (
                outputs.presence_logits[idx].float()
                if getattr(outputs, "presence_logits", None) is not None
                else None
            )
            semantic_seg = (
                outputs.semantic_seg[idx : idx + 1].float()
                if getattr(outputs, "semantic_seg", None) is not None
                else None
            )

            if "instance_masks" in sample and "instance_boxes" in sample:
                gt_masks_cpu = sample["instance_masks"]
                gt_boxes = sample["instance_boxes"].to(self.device, dtype=torch.float32)
            else:
                gt_np = (sample["mask"].squeeze(0).detach().cpu().numpy() > 0.5).astype(
                    np.uint8
                )
                gt_masks_cpu, gt_boxes_cpu = _extract_instances_from_mask(gt_np)
                gt_boxes = gt_boxes_cpu.to(self.device, dtype=torch.float32)

            num_gt = gt_masks_cpu.shape[0]
            mh, mw = int(pred_masks_q.shape[-2]), int(pred_masks_q.shape[-1])
            loss_i = pred_logits_q.new_tensor(0.0)

            # 1. Semantic segmentation head loss
            if semantic_seg is not None:
                sem_up = F.interpolate(
                    semantic_seg,
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                )
                loss_i = (
                    loss_i
                    + 5.0 * focal_loss_fn(sem_up, target_union)
                    + dice_loss_fn(sem_up, target_union)
                )

            # 2. Global concept presence loss
            if presence_logit is not None:
                pres_target = torch.full_like(
                    presence_logit, 1.0 if num_gt > 0 else 0.0
                )
                loss_i = loss_i + F.binary_cross_entropy_with_logits(
                    presence_logit, pres_target
                )

            # 3. DETR Hungarian-matched query losses
            cls_targets = torch.zeros_like(pred_logits_q)
            if num_gt > 0:
                gt_masks_small = (
                    F.interpolate(
                        gt_masks_cpu.unsqueeze(1).to(dtype=torch.uint8),
                        size=(mh, mw),
                        mode="nearest",
                    )
                    .squeeze(1)
                    .to(self.device, dtype=torch.float32)
                )
                q_ind, m_ind = _match_queries_to_targets(
                    pred_logits_q, pred_boxes_q, pred_masks_q, gt_boxes, gt_masks_small
                )
                if q_ind:
                    q_t = torch.tensor(q_ind, dtype=torch.long, device=self.device)
                    m_t = torch.tensor(m_ind, dtype=torch.long, device=self.device)
                    cls_targets[q_t] = 1.0

                    matched_masks = pred_masks_q[q_t].unsqueeze(1)
                    matched_gt_masks = gt_masks_small[m_t].unsqueeze(1)
                    loss_i = (
                        loss_i
                        + 5.0 * focal_loss_fn(matched_masks, matched_gt_masks)
                        + dice_loss_fn(matched_masks, matched_gt_masks)
                    )

                    matched_boxes = pred_boxes_q[q_t]
                    matched_gt_boxes = gt_boxes[m_t]
                    loss_i = (
                        loss_i
                        + 5.0 * F.l1_loss(matched_boxes, matched_gt_boxes)
                        + 2.0
                        * _generalized_box_iou_loss(matched_boxes, matched_gt_boxes)
                    )

            loss_i = loss_i + 2.0 * focal_loss_fn(
                pred_logits_q.unsqueeze(0), cls_targets.unsqueeze(0)
            )
            sample_losses.append(loss_i)

            # Build evaluation union mask logits matching SamGeo3 post-processing
            with torch.no_grad():
                scores = pred_logits_q.sigmoid()
                if presence_logit is not None:
                    scores = scores * presence_logit.sigmoid().reshape(())
                keep = scores > self.sam3_score_threshold
                if bool(keep.any()):
                    kept_masks = F.interpolate(
                        pred_masks_q[keep].unsqueeze(0),
                        size=(orig_h, orig_w),
                        mode="bilinear",
                        align_corners=False,
                    )  # (1, K, H, W)
                    eval_logits = kept_masks.max(dim=1, keepdim=True).values
                else:
                    eval_logits = torch.full(
                        (1, 1, orig_h, orig_w),
                        -10.0,
                        dtype=torch.float32,
                        device=self.device,
                    )
                eval_preds.append(eval_logits)

        total_loss = torch.stack(sample_losses).mean()
        return total_loss, eval_preds, targets

    def _compute_batch_loss(
        self, batch: List[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        if self.model_version == "sam3":
            return self._forward_and_loss_sam3(batch)
        if self.model_version == "sam":
            preds, iou_preds, targets = self._forward_sam1(batch)
        else:
            preds, iou_preds, targets = self._forward_sam2(batch)

        sample_losses = []
        for pred, iou_pred, target in zip(preds, iou_preds, targets, strict=False):
            if isinstance(self.loss_fn, SAMLoss):
                sample_losses.append(
                    self.loss_fn(pred, target, iou_predictions=iou_pred)
                )
            else:
                sample_losses.append(self.loss_fn(pred, target))

        total_loss = torch.stack(sample_losses).mean()
        return total_loss, preds, targets

    def _get_amp_context(self, mixed_precision: bool):
        from contextlib import nullcontext

        if not mixed_precision or self.device.type != "cuda":
            return nullcontext(), None
        dtype = common.get_autocast_dtype(self.device)
        if dtype is None:
            return nullcontext(), None
        return torch.amp.autocast(device_type="cuda", dtype=dtype), dtype

    def train(
        self,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
        output_dir: Union[str, os.PathLike] = "./checkpoints",
        epochs: int = 10,
        batch_size: int = 2,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        scheduler: str = "cosine",
        grad_accum_steps: int = 1,
        max_grad_norm: Optional[float] = 1.0,
        mixed_precision: bool = True,
        save_best: bool = True,
        save_last: bool = True,
        merge_lora_on_save: bool = True,
        early_stopping_patience: Optional[int] = None,
        num_workers: int = 0,
        shuffle: bool = True,
        show_progress: bool = True,
        callback: Optional[Callable[[int, Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Run the fine-tuning loop.

        Args:
            train_dataset: Training dataset (e.g., :class:`GeoSAMDataset` or
                :class:`TorchGeoSAMDataset`).
            val_dataset: Optional validation dataset evaluated at the end of
                each epoch.
            output_dir: Directory where checkpoints and ``history.json`` are
                saved. Defaults to ``"./checkpoints"``.
            epochs: Number of training epochs. Defaults to 10.
            batch_size: Batch size per optimizer step (before gradient
                accumulation). Defaults to 2.
            lr: Learning rate for AdamW. Defaults to 1e-4.
            weight_decay: Weight decay for AdamW. Defaults to 1e-4.
            scheduler: Learning rate schedule: ``"cosine"``, ``"step"``, or
                ``"none"``. Defaults to ``"cosine"``.
            grad_accum_steps: Number of mini-batches to accumulate gradients
                before stepping the optimizer. Defaults to 1.
            max_grad_norm: Maximum gradient norm for clipping, or None to
                disable. Defaults to 1.0.
            mixed_precision: Use CUDA AMP mixed precision when running on GPU.
                Defaults to True.
            save_best: Save the best checkpoint (lowest validation loss if
                ``val_dataset`` is provided, otherwise lowest training loss).
                When using ``save_best`` or ``early_stopping_patience``, pass a
                ``val_dataset`` to avoid selecting checkpoints on training loss.
                Defaults to True.
            save_last: Save the final epoch checkpoint. Defaults to True.
            merge_lora_on_save: When ``use_lora=True``, fold LoRA weights into
                standard linear weights in saved checkpoints so they load
                directly into ``SamGeo`` / ``SamGeo2``. Defaults to True.
            early_stopping_patience: Stop training early if the monitored loss
                does not improve for this many consecutive epochs. Defaults to
                None (disabled).
            num_workers: Number of DataLoader worker processes. Defaults to 0.
            shuffle: Shuffle training dataset each epoch. Automatically disabled
                for :class:`TorchGeoSAMDataset` using a random sampler.
                Defaults to True.
            show_progress: Display tqdm progress bars. Defaults to True.
            callback: Optional callable ``callback(epoch, epoch_metrics)``
                invoked at the end of each epoch.

        Returns:
            dict: Training history dictionary containing ``"train_loss"``,
            ``"val_loss"``, ``"val_iou"``, ``"val_dice"``, ``"lr"``,
            ``"best_loss"``, ``"best_checkpoint"``, and ``"last_checkpoint"``.
        """
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}.")
        if grad_accum_steps <= 0:
            raise ValueError(
                f"grad_accum_steps must be positive, got {grad_accum_steps}."
            )

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "No trainable parameters found. Unfreeze at least one model "
                "component or enable use_lora=True."
            )

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        if self.model_version == "sam":
            ckpt_ext = ".pth"
        elif self.model_version == "sam2":
            ckpt_ext = ".pt"
        else:
            ckpt_ext = "" if hasattr(self.model, "save_pretrained") else ".pt"

        effective_shuffle = shuffle and not (
            isinstance(train_dataset, TorchGeoSAMDataset)
            and train_dataset.sampler_type == "random"
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=effective_shuffle,
            num_workers=num_workers,
            collate_fn=collate_sam_batch,
        )

        optimizer = torch.optim.AdamW(
            trainable_params, lr=lr, weight_decay=weight_decay
        )
        if scheduler == "cosine":
            lr_sched: Optional[Any] = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs)
            )
        elif scheduler == "step":
            lr_sched = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=max(1, epochs // 3), gamma=0.5
            )
        elif scheduler == "none":
            lr_sched = None
        else:
            raise ValueError(
                f"scheduler must be 'cosine', 'step', or 'none'; got '{scheduler}'."
            )

        _, amp_dtype = self._get_amp_context(mixed_precision)
        use_scaler = amp_dtype == torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        history: Dict[str, Any] = {
            "train_loss": [],
            "val_loss": [],
            "val_iou": [],
            "val_dice": [],
            "lr": [],
            "best_loss": float("inf"),
            "best_checkpoint": None,
            "last_checkpoint": None,
        }

        epochs_without_improvement = 0
        best_ckpt_path = output_path / f"best_{self.model_version}{ckpt_ext}"
        last_ckpt_path = output_path / f"last_{self.model_version}{ckpt_ext}"

        for epoch in range(1, epochs + 1):
            if epoch > 1 and isinstance(train_dataset, TorchGeoSAMDataset):
                train_dataset.refresh_queries()

            self._set_train_eval_modes(training=True)
            running_loss_t: Optional[torch.Tensor] = None
            num_samples = 0
            num_steps = len(train_loader)
            optimizer.zero_grad(set_to_none=True)

            pbar = tqdm(
                train_loader,
                desc=f"Epoch {epoch}/{epochs}",
                disable=not show_progress,
                leave=False,
            )

            for step, batch in enumerate(pbar, start=1):
                group_start = ((step - 1) // grad_accum_steps) * grad_accum_steps
                group_size = min(grad_accum_steps, num_steps - group_start)
                amp_ctx, _ = self._get_amp_context(mixed_precision)
                with amp_ctx:
                    loss, _, _ = self._compute_batch_loss(batch)
                    scaled_loss = loss / float(max(1, group_size))

                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                is_step_boundary = (step % grad_accum_steps == 0) or (step == num_steps)
                if is_step_boundary:
                    if max_grad_norm is not None:
                        if use_scaler:
                            scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, max_grad_norm)
                    if use_scaler:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                batch_len = len(batch)
                loss_detached = loss.detach().float()
                weighted_loss = loss_detached * float(batch_len)
                running_loss_t = (
                    weighted_loss
                    if running_loss_t is None
                    else running_loss_t + weighted_loss
                )
                num_samples += batch_len
                if show_progress:
                    pbar.set_postfix(loss=f"{float(loss_detached.item()):.4f}")

            current_lr = float(optimizer.param_groups[0]["lr"])
            if lr_sched is not None:
                lr_sched.step()

            avg_train_loss = (
                float(running_loss_t.item()) / max(1, num_samples)
                if running_loss_t is not None
                else 0.0
            )
            history["train_loss"].append(avg_train_loss)
            history["lr"].append(current_lr)

            epoch_metrics: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": avg_train_loss,
                "lr": current_lr,
            }

            monitored_loss = avg_train_loss
            if val_dataset is not None:
                val_stats = self.evaluate(
                    val_dataset,
                    batch_size=batch_size,
                    num_workers=num_workers,
                    mixed_precision=mixed_precision,
                    show_progress=False,
                )
                history["val_loss"].append(val_stats["loss"])
                history["val_iou"].append(val_stats["iou"])
                history["val_dice"].append(val_stats["dice"])
                epoch_metrics.update(
                    {
                        "val_loss": val_stats["loss"],
                        "val_iou": val_stats["iou"],
                        "val_dice": val_stats["dice"],
                    }
                )
                monitored_loss = val_stats["loss"]

            if math.isfinite(monitored_loss) and monitored_loss < history["best_loss"]:
                history["best_loss"] = monitored_loss
                epochs_without_improvement = 0
                if save_best:
                    self.save_checkpoint(best_ckpt_path, merge_lora=merge_lora_on_save)
                    history["best_checkpoint"] = str(best_ckpt_path)
            else:
                epochs_without_improvement += 1

            logger.info("Epoch %d/%d: %s", epoch, epochs, epoch_metrics)
            if callback is not None:
                callback(epoch, epoch_metrics)

            if (
                early_stopping_patience is not None
                and epochs_without_improvement >= early_stopping_patience
            ):
                logger.info(
                    "Early stopping triggered after %d epochs without improvement.",
                    epochs_without_improvement,
                )
                break

        if save_last:
            self.save_checkpoint(last_ckpt_path, merge_lora=merge_lora_on_save)
            history["last_checkpoint"] = str(last_ckpt_path)
        if save_best and history["best_checkpoint"] is None:
            logger.warning(
                "No epoch achieved a finite monitored loss; "
                "history['best_checkpoint'] remains None."
            )

        history_path = output_path / "history.json"
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        return history

    @torch.no_grad()
    def evaluate(
        self,
        dataset: Dataset,
        batch_size: int = 2,
        num_workers: int = 0,
        threshold: float = 0.5,
        mixed_precision: bool = True,
        show_progress: bool = False,
    ) -> Dict[str, float]:
        """Evaluate the model on a validation or test dataset.

        Args:
            dataset: Dataset to evaluate.
            batch_size: Batch size for evaluation. Defaults to 2.
            num_workers: Number of DataLoader worker processes. Defaults to 0.
            threshold: Sigmoid probability threshold for binary metrics.
                Defaults to 0.5.
            mixed_precision: Use CUDA AMP autocast during evaluation.
                Defaults to True.
            show_progress: Display a tqdm progress bar. Defaults to False.

        Returns:
            dict: Mean metrics across samples: ``"loss"``, ``"iou"``,
            ``"dice"``, ``"precision"``, and ``"recall"``.
        """
        self._set_train_eval_modes(training=False)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=collate_sam_batch,
        )

        total_loss = 0.0
        metrics_acc = {"iou": 0.0, "dice": 0.0, "precision": 0.0, "recall": 0.0}
        num_samples = 0

        for batch in tqdm(
            loader, desc="Evaluating", disable=not show_progress, leave=False
        ):
            amp_ctx, _ = self._get_amp_context(mixed_precision)
            with amp_ctx:
                loss, preds, targets = self._compute_batch_loss(batch)
            total_loss += float(loss.item()) * len(batch)

            for pred, target in zip(preds, targets, strict=False):
                m = compute_segmentation_metrics(pred, target, threshold=threshold)
                for k, v in m.items():
                    metrics_acc[k] += v
                num_samples += 1

        denom = max(1, num_samples)
        return {
            "loss": total_loss / denom,
            "iou": metrics_acc["iou"] / denom,
            "dice": metrics_acc["dice"] / denom,
            "precision": metrics_acc["precision"] / denom,
            "recall": metrics_acc["recall"] / denom,
        }

    def save_checkpoint(
        self,
        path: Union[str, os.PathLike],
        merge_lora: bool = True,
    ) -> str:
        """Save the fine-tuned model checkpoint in native SAM / SAM 2 / SAM 3 format.

        - SAM 1 (``model_version="sam"``): writes a raw ``state_dict`` loadable
          by ``SamGeo(model_type=..., checkpoint=path)``.
        - SAM 2 (``model_version="sam2"``): writes ``{"model": state_dict}``
          loadable by ``SamGeo2(model_id=..., checkpoint=path)``.
        - SAM 3 (``model_version="sam3"``): writes a Hugging Face directory via
          ``save_pretrained`` (with processor config) loadable directly by
          ``SamGeo3(backend="transformers", model_id=path)``.

        Args:
            path: Output checkpoint file path (SAM 1 / SAM 2) or directory
                (SAM 3 Hugging Face model).
            merge_lora: If True and LoRA adapters are active, fold LoRA weights
                into standard linear layer weights in the saved state_dict
                without modifying the live training model. Defaults to True.

        Returns:
            str: Path to the saved checkpoint file or directory.
        """
        out_path = Path(path)

        if merge_lora:
            state_dict = get_merged_state_dict(self.model)
        else:
            state_dict = {
                k: v.detach().cpu() for k, v in self.model.state_dict().items()
            }

        if self.model_version == "sam3" and hasattr(self.model, "save_pretrained"):
            has_lora = any(isinstance(m, LoRALinear) for m in self.model.modules())
            if has_lora and not merge_lora:
                raise ValueError(
                    "Saving an unmerged LoRA checkpoint in Hugging Face "
                    "directory format is not supported for SAM 3; pass "
                    "merge_lora=True."
                )
            out_path.mkdir(parents=True, exist_ok=True)
            self.model.save_pretrained(out_path, state_dict=state_dict)
            if self.processor is not None and hasattr(
                self.processor, "save_pretrained"
            ):
                self.processor.save_pretrained(out_path)
            return str(out_path)

        out_path.parent.mkdir(parents=True, exist_ok=True)
        if self.model_version == "sam":
            torch.save(state_dict, out_path)
        else:
            torch.save({"model": state_dict}, out_path)
        return str(out_path)

    def load_checkpoint(
        self,
        path: Union[str, os.PathLike],
        strict: bool = True,
    ) -> None:
        """Load weights from a saved checkpoint into the model.

        If the live model has active :class:`LoRALinear` adapters and the
        checkpoint contains merged (vanilla) linear keys, weights are remapped
        into each adapter's ``base`` linear layer and ``lora_B`` is zeroed so
        the model reproduces the loaded checkpoint exactly while remaining
        trainable.

        Args:
            path: Path to a checkpoint file saved by :meth:`save_checkpoint`, a
                Hugging Face SAM 3 directory, or an official SAM checkpoint.
            strict: Passed to ``load_state_dict``. Defaults to True.
        """
        ckpt_path = Path(path)
        if ckpt_path.is_dir() and self.model_version == "sam3":
            from transformers import Sam3Model

            loaded = Sam3Model.from_pretrained(ckpt_path)
            state_dict: Dict[str, torch.Tensor] = loaded.state_dict()
        else:
            ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
            if (
                isinstance(ckpt, dict)
                and "model" in ckpt
                and isinstance(ckpt["model"], dict)
            ):
                state_dict = ckpt["model"]
            else:
                state_dict = ckpt

        lora_modules = {
            name: mod
            for name, mod in self.model.named_modules()
            if isinstance(mod, LoRALinear)
        }
        if lora_modules:
            remapped = dict(state_dict)
            did_remap = False
            for name, lora_mod in lora_modules.items():
                base_w_key = f"{name}.base.weight"
                plain_w_key = f"{name}.weight"
                if base_w_key not in remapped and plain_w_key in remapped:
                    did_remap = True
                    remapped[base_w_key] = remapped.pop(plain_w_key)
                    plain_b_key = f"{name}.bias"
                    if plain_b_key in remapped:
                        remapped[f"{name}.base.bias"] = remapped.pop(plain_b_key)
                    remapped[f"{name}.lora_A.weight"] = (
                        lora_mod.lora_A.weight.detach().clone()
                    )
                    remapped[f"{name}.lora_B.weight"] = torch.zeros_like(
                        lora_mod.lora_B.weight
                    )
            if did_remap:
                logger.warning(
                    "Remapped merged checkpoint weights into %d LoRA base layers "
                    "(lora_B reset to zero).",
                    len(lora_modules),
                )
            state_dict = remapped

        self.model.load_state_dict(state_dict, strict=strict)

    def to_samgeo(
        self,
        checkpoint_path: Optional[Union[str, os.PathLike]] = None,
        automatic: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Export the fine-tuned model as ``SamGeo``, ``SamGeo2``, or ``SamGeo3``.

        Args:
            checkpoint_path: Path to save the merged checkpoint before loading
                into ``SamGeo`` / ``SamGeo2`` / ``SamGeo3``. If None, writes to
                a temporary location inside ``samgeo.common.make_temp_dir()``.
            automatic: For SAM 1 / SAM 2, whether to initialize in automatic
                mask generator mode (True) or prompt predictor mode (False).
                Ignored for SAM 3. Defaults to False.
            **kwargs: Additional keyword arguments forwarded to ``SamGeo``,
                ``SamGeo2``, or ``SamGeo3``.

        Returns:
            SamGeo, SamGeo2, or SamGeo3: Ready-to-use geospatial inference wrapper.
        """
        if checkpoint_path is None:
            if self.model_version == "sam":
                name = "finetuned_sam.pth"
            elif self.model_version == "sam2":
                name = "finetuned_sam2.pt"
            else:
                name = "finetuned_sam3"
            checkpoint_path = os.path.join(common.make_temp_dir(), name)
        saved_path = self.save_checkpoint(checkpoint_path, merge_lora=True)

        if self.model_version == "sam":
            from samgeo.samgeo import SamGeo

            return SamGeo(
                model_type=self.model_type,
                checkpoint=saved_path,
                automatic=automatic,
                device=str(self.device),
                **kwargs,
            )

        if self.model_version == "sam2":
            from samgeo.samgeo2 import SamGeo2

            return SamGeo2(
                model_id=self.model_type,
                checkpoint=saved_path,
                automatic=automatic,
                device=str(self.device),
                **kwargs,
            )

        from samgeo.samgeo3 import SamGeo3

        return SamGeo3(
            backend="transformers",
            model_id=saved_path,
            device=str(self.device),
            **kwargs,
        )


def finetune_sam(
    images_dir: Optional[Union[str, os.PathLike]] = None,
    masks_dir: Optional[Union[str, os.PathLike]] = None,
    image_paths: Optional[Sequence[Union[str, os.PathLike]]] = None,
    mask_paths: Optional[Sequence[Union[str, os.PathLike]]] = None,
    output_dir: Union[str, os.PathLike] = "./checkpoints",
    model_version: str = "sam",
    model_type: Optional[str] = None,
    checkpoint: Optional[str] = None,
    val_ratio: float = 0.2,
    epochs: int = 10,
    batch_size: int = 2,
    lr: float = 1e-4,
    prompt_type: str = "box",
    text_prompt: Optional[str] = None,
    use_lora: bool = False,
    lora_rank: int = 4,
    augment: bool = True,
    bands: Optional[List[int]] = None,
    device: Optional[str] = None,
    seed: int = 42,
    **kwargs: Any,
) -> Dict[str, Any]:
    """High-level helper to fine-tune SAM 1, SAM 2, or SAM 3 in one call.

    Args:
        images_dir: Directory of training image tiles.
        masks_dir: Directory of training mask tiles matching ``images_dir``.
        image_paths: Explicit list of image file paths (alternative to
            ``images_dir``).
        mask_paths: Explicit list of mask file paths (alternative to
            ``masks_dir``).
        output_dir: Directory to save checkpoints and training history.
        model_version: ``"sam"``, ``"sam2"``, or ``"sam3"``. Defaults to
            ``"sam"``.
        model_type: SAM / SAM 2 / SAM 3 model variant.
        checkpoint: Optional starting checkpoint path or directory.
        val_ratio: Fraction of samples used for validation when at least 2
            samples exist. Set to 0.0 to disable validation splitting.
            Defaults to 0.2.
        epochs: Number of training epochs. Defaults to 10.
        batch_size: Mini-batch size. Defaults to 2.
        lr: Learning rate. Defaults to 1e-4.
        prompt_type: ``"box"``, ``"point"``, ``"both"``, or ``"none"`` (for
            SAM 1 / SAM 2).
        text_prompt: Concept text prompt for SAM 3 fine-tuning (e.g.,
            ``"building"``). Defaults to None (uses ``"object"``).
        use_lora: Enable LoRA on the image/vision encoder. Defaults to False.
        lora_rank: LoRA rank when ``use_lora=True``. Defaults to 4.
        augment: Enable geometric data augmentations for training.
        bands: Optional 3-band list for multi-band GeoTIFFs.
        device: Computation device (``"cuda"`` or ``"cpu"``).
        seed: Random seed. Defaults to 42.
        **kwargs: Additional keyword arguments forwarded to
            :meth:`SamGeoFinetuner.train`.

    Returns:
        dict: Training history dictionary returned by
        :meth:`SamGeoFinetuner.train`.
    """
    if images_dir is not None and masks_dir is not None:
        all_images, all_masks = _match_image_mask_dirs(images_dir, masks_dir)
    elif image_paths is not None and mask_paths is not None:
        all_images = [str(p) for p in image_paths]
        all_masks = [str(p) for p in mask_paths]
    else:
        raise ValueError(
            "Provide either (images_dir, masks_dir) or (image_paths, mask_paths)."
        )

    is_sam3 = model_version.lower() == "sam3"
    val_ds: Optional[GeoSAMDataset] = None
    if val_ratio > 0.0 and len(all_images) >= 2:
        tr_imgs, tr_msks, va_imgs, va_msks = split_dataset_paths(
            all_images, all_masks, val_ratio=val_ratio, seed=seed
        )
        train_ds = GeoSAMDataset(
            image_paths=tr_imgs,
            mask_paths=tr_msks,
            bands=bands,
            prompt_type=prompt_type,
            augment=augment,
            text_prompt=text_prompt,
            return_all_instances=is_sam3,
            seed=seed,
        )
        val_ds = GeoSAMDataset(
            image_paths=va_imgs,
            mask_paths=va_msks,
            bands=bands,
            prompt_type=prompt_type,
            bbox_shift=0,
            augment=False,
            text_prompt=text_prompt,
            return_all_instances=is_sam3,
            seed=seed,
        )
    else:
        train_ds = GeoSAMDataset(
            image_paths=all_images,
            mask_paths=all_masks,
            bands=bands,
            prompt_type=prompt_type,
            augment=augment,
            text_prompt=text_prompt,
            return_all_instances=is_sam3,
            seed=seed,
        )

    finetuner = SamGeoFinetuner(
        model_version=model_version,
        model_type=model_type,
        checkpoint=checkpoint,
        device=device,
        use_lora=use_lora,
        lora_rank=lora_rank,
        text_prompt=text_prompt or "object",
    )
    return finetuner.train(
        train_dataset=train_ds,
        val_dataset=val_ds,
        output_dir=output_dir,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        **kwargs,
    )


__all__ = [
    "DiceLoss",
    "FocalLoss",
    "GeoSAMDataset",
    "LoRALinear",
    "SAMLoss",
    "SamGeoFinetuner",
    "TorchGeoSAMDataset",
    "collate_sam_batch",
    "compute_segmentation_metrics",
    "extract_prompts_from_mask",
    "finetune_sam",
    "get_merged_state_dict",
    "inject_lora",
    "merge_lora",
    "prepare_training_tiles",
    "split_dataset_paths",
]
