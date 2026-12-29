"""Out-of-bounds point prompts must be dropped together with their labels."""

from contextlib import nullcontext

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point

pytest.importorskip("torch")

from samgeo import common, samgeo2  # noqa: E402

from tests.test_samgeo3 import _load_samgeo3  # noqa: E402

# The second point lies outside the 10x10 raster
POINTS = [[2.5, 7.5], [50.0, 50.0], [4.5, 5.5]]


@pytest.fixture
def raster(tmp_path):
    path = str(tmp_path / "raster.tif")
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 10, 1, 1),
    ) as dst:
        dst.write(np.zeros((10, 10), dtype="uint8"), 1)
    return path


def _inputs(kind):
    if kind == "list":
        return POINTS
    return gpd.GeoDataFrame(geometry=[Point(*p) for p in POINTS], crs="EPSG:4326")


class _Seen(Exception):
    """Stops the call once the model has received the prompts."""


def _record(seen, points, labels):
    seen.update(points=np.asarray(points), labels=np.asarray(labels))
    raise _Seen


def _check(seen, labels):
    np.testing.assert_array_equal(seen["points"], [[[2, 2]], [[4, 4]]])
    assert seen["labels"].ravel().tolist() == [1, 0]
    assert seen["labels"].shape == (2, 1)


LABELS = [[1, 1, 0], np.array([1, 1, 0]), np.array([[1], [1], [0]])]


@pytest.mark.parametrize("labels", LABELS, ids=["list", "flat", "column"])
@pytest.mark.parametrize("kind", ["list", "geodataframe"])
def test_samgeo2_drops_labels_with_points(raster, kind, labels):
    seen = {}

    class Predictor:
        def predict_batch(self, point_coords_batch, point_labels_batch, **kwargs):
            _record(seen, point_coords_batch[0], point_labels_batch[0])

    model = samgeo2.SamGeo2.__new__(samgeo2.SamGeo2)
    model.source = raster
    model.image_batch = [None]
    model.predictor = Predictor()
    model._autocast_dtype = None

    with pytest.raises(_Seen):
        model.predict_by_points(
            _inputs(kind), point_labels_batch=labels, point_crs="EPSG:4326"
        )

    _check(seen, labels)


@pytest.mark.parametrize("labels", LABELS, ids=["list", "flat", "column"])
@pytest.mark.parametrize("kind", ["list", "geodataframe"])
def test_samgeo3_drops_labels_with_points(monkeypatch, raster, kind, labels):
    module = _load_samgeo3(monkeypatch)
    module.common.coords_to_xy = common.coords_to_xy
    seen = {}

    class Model:
        inst_interactive_predictor = object()

        def predict_inst_batch(self, state, points, labels, **kwargs):
            _record(seen, points[0], labels[0])

    model = module.SamGeo3.__new__(module.SamGeo3)
    model.backend = "meta"
    model.source = raster
    model.inference_state = model.batch_state = {}
    model.images_batch = [None]
    model.model = Model()
    model._meta_autocast = nullcontext

    with pytest.raises(_Seen):
        model.generate_masks_by_points_patch(
            _inputs(kind), point_labels_batch=labels, point_crs="EPSG:4326"
        )

    _check(seen, labels)


def test_samgeo2_selects_mask_when_one_point_remains(raster):
    """With one point left, the model returns (C, H, W) with no batch axis."""

    class Predictor:
        def predict_batch(self, **kwargs):
            masks = np.stack([np.full((10, 10), i) for i in range(3)])
            return [masks], [np.zeros(3)], [masks]

    sam = samgeo2.SamGeo2.__new__(samgeo2.SamGeo2)
    sam.source, sam.predictor = raster, Predictor()
    sam.image_batch, sam._autocast_dtype = [None], None

    sam.predict_by_points(
        [[2, 2], [50, 50]], point_crs="EPSG:4326", multimask_output=True, index=1
    )

    assert [m["area"] for m in sam.masks] == [100]
