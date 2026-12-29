#!/usr/bin/env python

"""Tests for `samgeo` package."""

import math
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import rasterio
from rasterio.transform import from_origin

from samgeo import common


class TestCommon(unittest.TestCase):
    """Tests for the common.py module."""

    def setUp(self):
        """Set up test fixtures, if any."""

    def tearDown(self):
        """Tear down test fixtures, if any."""

    def test_choose_device_uses_fp16_autocast_before_ampere(self):
        import torch

        # choose_device turns on TF32 for Ampere; put the flags back afterwards
        matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
        self.addCleanup(setattr, matmul, "allow_tf32", matmul.allow_tf32)
        self.addCleanup(setattr, cudnn, "allow_tf32", cudnn.allow_tf32)

        for major, expected in [(7, torch.float16), (8, torch.bfloat16)]:
            with (
                mock.patch("torch.cuda.is_available", return_value=True),
                mock.patch("torch.cuda.empty_cache"),
                mock.patch(
                    "torch.cuda.get_device_properties",
                    return_value=mock.Mock(major=major),
                ),
                mock.patch("torch.autocast") as autocast,
            ):
                common.choose_device()
            self.assertEqual(autocast.call_args.kwargs["dtype"], expected)

    def test_choose_device_can_leave_autocast_to_the_caller(self):
        import torch

        matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
        self.addCleanup(setattr, matmul, "allow_tf32", matmul.allow_tf32)
        self.addCleanup(setattr, cudnn, "allow_tf32", cudnn.allow_tf32)

        with (
            mock.patch("torch.cuda.is_available", return_value=True),
            mock.patch("torch.cuda.empty_cache"),
            mock.patch(
                "torch.cuda.get_device_properties", return_value=mock.Mock(major=8)
            ),
            mock.patch("torch.autocast") as autocast,
        ):
            common.choose_device(enable_autocast=False)
        autocast.assert_not_called()

    def test_get_autocast_dtype(self):
        import torch

        self.assertIsNone(common.get_autocast_dtype("cpu"))
        for major, expected in [(7, torch.float16), (8, torch.bfloat16)]:
            with mock.patch(
                "torch.cuda.get_device_properties",
                return_value=mock.Mock(major=major),
            ) as props:
                self.assertEqual(common.get_autocast_dtype("cuda:1"), expected)
            self.assertEqual(props.call_args.args[0], torch.device("cuda:1"))

    def test_raster_to_vector_uint32_mask(self):
        import geopandas as gpd

        data = np.zeros((1, 20, 20), dtype=np.uint32)
        data[0, 2:6, 2:6] = 70000  # above uint16, inside int32
        data[0, 10:15, 10:15] = 3
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "mask.tif")
            out = os.path.join(tmp, "mask.geojson")
            with rasterio.open(
                src, "w", driver="GTiff", width=20, height=20, count=1,
                dtype="uint32", crs="EPSG:3857",
                transform=from_origin(0, 20, 1, 1),
            ) as dst:
                dst.write(data)
            common.raster_to_vector(src, out)
            values = sorted(gpd.read_file(out)["value"].astype(int))
        self.assertEqual(values, [3, 70000])

    def test_shapes_compatible_casts_and_guards_on_old_rasterio(self):
        with mock.patch.object(
            common, "_rasterio_shapes_supports_wide_ints", return_value=False
        ):
            band = np.array([[0, 5]], dtype=np.uint32)
            self.assertEqual(common._shapes_compatible(band).dtype, np.int32)
            same = np.array([[0, 5]], dtype=np.uint16)
            self.assertIs(common._shapes_compatible(same), same)
            too_big = np.array([[2**31]], dtype=np.uint64)
            with self.assertRaises(ValueError):
                common._shapes_compatible(too_big)

    def test_shapes_compatible_keeps_wide_ints_on_new_rasterio(self):
        with mock.patch.object(
            common, "_rasterio_shapes_supports_wide_ints", return_value=True
        ):
            big = np.array([[0, 2**31]], dtype=np.uint32)
            self.assertIs(common._shapes_compatible(big), big)

    def test_is_colab(self):
        self.assertFalse(common.is_colab())

    def test_check_file_path(self):
        self.assertTrue(common.check_file_path("tests/test_common.py"))

    def test_temp_file_path(self):
        self.assertFalse(os.path.exists(common.temp_file_path(extension=".tif")))

    def test_prepare_image_for_sam_multichannel_array(self):
        image = np.zeros((4, 5, 5), dtype=np.uint8)
        image[..., 0] = 10
        image[..., 1] = 20
        image[..., 2] = 30
        image[..., 3] = 40
        image[..., 4] = 50

        rgb = common.prepare_image_for_sam(image)
        self.assertEqual(rgb.shape, (4, 5, 3))
        np.testing.assert_array_equal(rgb[..., 0], image[..., 0])
        np.testing.assert_array_equal(rgb[..., 1], image[..., 1])
        np.testing.assert_array_equal(rgb[..., 2], image[..., 2])

        false_color = common.prepare_image_for_sam(image, bands=[5, 3, 1])
        np.testing.assert_array_equal(false_color[..., 0], image[..., 4])
        np.testing.assert_array_equal(false_color[..., 1], image[..., 2])
        np.testing.assert_array_equal(false_color[..., 2], image[..., 0])

    def test_read_image_for_sam_multiband_geotiff(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            image = os.path.join(tmpdir, "multiband.tif")
            data = np.zeros((5, 4, 6), dtype=np.uint8)
            for band in range(data.shape[0]):
                data[band] = (band + 1) * 10

            with rasterio.open(
                image,
                "w",
                driver="GTiff",
                height=data.shape[1],
                width=data.shape[2],
                count=data.shape[0],
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=from_origin(-180, 90, 1, 1),
            ) as dst:
                dst.write(data)

            rgb = common.read_image_for_sam(image)
            self.assertEqual(rgb.shape, (4, 6, 3))
            np.testing.assert_array_equal(rgb[..., 0], data[0])
            np.testing.assert_array_equal(rgb[..., 1], data[1])
            np.testing.assert_array_equal(rgb[..., 2], data[2])

            false_color = common.read_image_for_sam(image, bands=[5, 3, 1])
            np.testing.assert_array_equal(false_color[..., 0], data[4])
            np.testing.assert_array_equal(false_color[..., 1], data[2])
            np.testing.assert_array_equal(false_color[..., 2], data[0])

    def test_raster_to_vector_empty_mask(self):
        """An all-zero mask vectorizes to an empty layer, not a crash.

        Regression: when a segmentation produces no foreground pixels,
        raster_to_vector built a GeoDataFrame with no geometry column and
        raised "no active geometry column" from geopandas. It should instead
        write a valid, empty GeoJSON FeatureCollection.
        """
        import json

        with tempfile.TemporaryDirectory() as tmpdir:
            mask_path = os.path.join(tmpdir, "empty_mask.tif")
            data = np.zeros((1, 8, 8), dtype=np.uint8)
            with rasterio.open(
                mask_path,
                "w",
                driver="GTiff",
                height=8,
                width=8,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=from_origin(-180, 90, 1, 1),
            ) as dst:
                dst.write(data)

            out = os.path.join(tmpdir, "out.geojson")
            common.raster_to_vector(mask_path, out)
            self.assertTrue(os.path.exists(out))
            with open(out) as f:
                fc = json.load(f)
            self.assertEqual(fc["type"], "FeatureCollection")
            self.assertEqual(fc["features"], [])

    def test_bbox_to_xy_in_raster_crs(self):
        """A bbox given in the raster's own CRS converts to pixel coordinates.

        Regression: when coord_crs matched the raster CRS the map coordinates
        were never passed through the raster transform, so they were treated
        as pixel indices and the box was dropped or returned unconverted.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            image = os.path.join(tmpdir, "image.tif")
            data = np.zeros((1, 20, 40), dtype=np.uint8)
            with rasterio.open(
                image,
                "w",
                driver="GTiff",
                height=20,
                width=40,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=from_origin(-180, 90, 1, 1),
            ) as dst:
                dst.write(data)

            # [minx, miny, maxx, maxy] -> [left, top, right, bottom] in pixels
            box = common.bbox_to_xy(image, [[-170, 71, -150, 80]], "EPSG:4326")
            self.assertEqual(box, [10, 10, 30, 19])
            # SamGeo.predict checks isinstance(coords[0], int) to pick the single-box path
            self.assertIsInstance(box[0], int)

            boxes = common.bbox_to_xy(
                image, [[-170, 71, -150, 80], [-179, 72, -175, 75]], "EPSG:4326"
            )
            self.assertEqual(boxes, [[10, 10, 30, 19], [1, 15, 5, 18]])

    def test_region_groups_custom_properties(self):
        """A custom property list works and always includes the label column."""
        array = np.zeros((60, 60), dtype=np.uint8)
        array[5:25, 5:25] = 1
        array[30:33, 30:33] = 1  # 9 pixels, removed by min_size=10
        array[40:55, 40:55] = 1

        _, df = common.region_groups(array, min_size=10)
        self.assertEqual(df["label"].tolist(), [1, 2])
        self.assertIn("elongation", df.columns)

        for properties in (["label", "area"], ["area", "perimeter"], ["perimeter"]):
            with self.subTest(properties=properties):
                _, df = common.region_groups(array, min_size=10, properties=properties)
                self.assertEqual(df["label"].tolist(), [1, 2])
                self.assertTrue(set(properties) <= set(df.columns))
                self.assertNotIn("elongation", df.columns)

    def test_github_raw_url(self):
        self.assertEqual(
            common.github_raw_url(
                "https://github.com/opengeos/segment-geospatial/blob/main/samgeo/samgeo.py"
            ),
            "https://raw.githubusercontent.com/opengeos/segment-geospatial/main/samgeo/samgeo.py",
        )

    def test_download_file(self):
        self.assertTrue(
            common.download_file(
                url="https://github.com/opengeos/leafmap/raw/master/examples/data/world_cities.csv"
            )
        )

    def test_image_to_cog(self):
        image = "https://github.com/opengeos/data/raw/main/raster/landsat7.tif"
        cog = "tests/data/landsat7_cog.tif"

        common.image_to_cog(image, cog)

        self.assertTrue(os.path.exists(cog))

    def test_vector_to_geojson(self):
        vector = "https://github.com/opengeos/leafmap/raw/master/examples/data/world_cities.geojson"
        self.assertIsInstance(common.vector_to_geojson(vector), dict)

    def test_tms_to_geotiff(self):
        bbox = [-95.3704, 29.6762, -95.368, 29.6775]
        image = "satellite.tif"
        common.tms_to_geotiff(
            output=image, bbox=bbox, zoom=20, source="Satellite", overwrite=True
        )
        self.assertTrue(os.path.exists(image))

    def test_bbox_to_xy_far_raster_edges(self):
        """A box that ends on the right or bottom raster edge is accepted.

        Regression: rowcol floors the far edge to width or height, and the
        bounds test rejected it, so the raster bounds returned None.
        """
        with tempfile.TemporaryDirectory() as tmpdir:
            image = os.path.join(tmpdir, "image.tif")
            data = np.zeros((1, 20, 40), dtype=np.uint8)
            with rasterio.open(
                image,
                "w",
                driver="GTiff",
                height=20,
                width=40,
                count=1,
                dtype=data.dtype,
                crs="EPSG:4326",
                transform=from_origin(-180, 90, 1, 1),
            ) as dst:
                dst.write(data)

            # The far edges are exclusive: width and height are valid values
            self.assertEqual(
                common.bbox_to_xy(image, [-180, 70, -140, 90], "EPSG:4326"),
                [0, 0, 40, 20],
            )
            self.assertEqual(
                common.bbox_to_xy(image, [-150, 71, -140, 80], "EPSG:4326"),
                [30, 10, 40, 19],
            )
            # Float error on the far edge is accepted
            self.assertEqual(
                common.bbox_to_xy(image, [-150, 71, -140 + 1e-9, 80], "EPSG:4326"),
                [30, 10, 40, 19],
            )
            self.assertEqual(
                common.bbox_to_xy(image, [-150, 71, -140 - 1e-9, 80], "EPSG:4326"),
                [30, 10, 40, 19],
            )
            # A box that overhangs the raster stays rejected
            self.assertIsNone(
                common.bbox_to_xy(image, [-150, 71, -139.5, 80], "EPSG:4326")
            )
            self.assertIsNone(
                common.bbox_to_xy(image, [-150, 69.5, -145, 80], "EPSG:4326")
            )
            # Also if a custom rounding function moves the edge into the raster
            for bbox in ([-180.25, 70, -140, 90], [-180, 70, -140, 90.25]):
                self.assertIsNone(
                    common.bbox_to_xy(image, bbox, "EPSG:4326", op=math.ceil)
                )
            self.assertEqual(
                common.bbox_to_xy(
                    image, [-180, 70, -140, 90], "EPSG:4326", op=math.ceil
                ),
                [0, 0, 40, 20],
            )

    def test_bbox_to_xy_full_extent_fractional_pixels(self):
        """The raster bounds give the full raster despite float error."""
        # width, height, pixel size, left, top
        rasters = [
            (300, 200, 0.3, 500000.1, 4000000.7),
            (257, 131, 0.1, 431234.56, 5212345.67),
            (101, 399, 2.7, 123456.789, 7654321.123),
            (333, 77, 0.6, 699999.9, 3999999.9),
            (64, 48, 10 / 3, 250000.0, 1000000.0),
        ]
        with tempfile.TemporaryDirectory() as tmpdir:
            image = os.path.join(tmpdir, "image.tif")
            for width, height, res, left, top in rasters:
                with rasterio.open(
                    image,
                    "w",
                    driver="GTiff",
                    height=height,
                    width=width,
                    count=1,
                    dtype="uint8",
                    crs="EPSG:32633",
                    transform=from_origin(left, top, res, res),
                ) as dst:
                    dst.write(np.zeros((1, height, width), dtype=np.uint8))
                    bounds = list(dst.bounds)
                with self.subTest(width=width, height=height, res=res):
                    self.assertEqual(
                        common.bbox_to_xy(image, bounds, "EPSG:32633"),
                        [0, 0, width, height],
                    )

    def test_prepare_erosion_kernel(self):
        """prepare_erosion_kernel normalizes shapes and arrays and rejects invalid inputs."""
        self.assertIsNone(common.prepare_erosion_kernel(None))

        k3 = common.prepare_erosion_kernel((3, 3))
        self.assertEqual(k3.shape, (3, 3))
        self.assertEqual(k3.dtype, np.uint8)
        np.testing.assert_array_equal(k3, np.ones((3, 3), np.uint8))

        k5 = common.prepare_erosion_kernel([5, 3])
        self.assertEqual(k5.shape, (5, 3))
        self.assertEqual(k5.dtype, np.uint8)
        np.testing.assert_array_equal(k5, np.ones((5, 3), np.uint8))

        custom = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
        self.assertIs(common.prepare_erosion_kernel(custom), custom)

        bool_kernel = np.array([[False, True], [True, True]], dtype=bool)
        converted = common.prepare_erosion_kernel(bool_kernel)
        self.assertEqual(converted.dtype, np.uint8)
        np.testing.assert_array_equal(
            converted, np.array([[0, 1], [1, 1]], dtype=np.uint8)
        )

        for dtype in (np.int64, np.float64):
            sparse = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=dtype)
            normalized = common.prepare_erosion_kernel(sparse)
            self.assertEqual(normalized.dtype, np.uint8)
            np.testing.assert_array_equal(normalized, custom)

        for bad in (
            (0, 3),
            (-3, 3),
            (3,),
            (3, 3, 3),
            (True, True),
            3,
            np.ones((3,), np.uint8),
            np.ones((0, 3), np.uint8),
            np.array([[1.0, np.nan], [1.0, 1.0]]),
            np.array([["1", "0"], ["0", "1"]]),
            np.ones((3, 3), dtype=np.complex64),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                common.prepare_erosion_kernel(bad)

    def _write_image(self, path, data, **profile):
        with rasterio.open(
            path,
            "w",
            driver="GTiff",
            height=data.shape[1],
            width=data.shape[2],
            count=data.shape[0],
            dtype=data.dtype,
            crs="EPSG:32633",
            transform=from_origin(500000, 4000000, 0.5, 0.5),
            **profile,
        ) as dst:
            dst.write(data)

    def test_tiff_to_tiff_mask_profile(self):
        """The mask is lossless whatever the format of the source image is.

        Regression: the mask was written with the profile of the source image.
        YCbCr JPEG images and nodata values outside uint8 raised an error, and
        other JPEG images gave a mask with compression noise.
        """
        gradient = np.tile(np.linspace(0, 255, 300, dtype=np.uint8), (3, 200, 1))
        jpeg = {"compress": "jpeg", "tiled": True}
        cases = {
            "jpeg ycbcr": (gradient, {**jpeg, "photometric": "ycbcr"}),
            "jpeg rgb": (gradient, jpeg),
            "nodata -9999": (gradient.astype(np.int16), {"nodata": -9999}),
            "nodata nan": (gradient.astype(np.float32), {"nodata": np.nan}),
            "nodata 0": (gradient, {"nodata": 0}),
        }

        def segment(image, mask_multiplier, **kwargs):
            return (image[..., 0] > 127).astype(np.uint8) * mask_multiplier

        for name, (data, profile) in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmpdir:
                image = os.path.join(tmpdir, "image.tif")
                mask = os.path.join(tmpdir, "mask.tif")
                self._write_image(image, data, **profile)
                common.tiff_to_tiff(
                    image, mask, segment, sample_size=(128, 128), bound=32
                )

                with rasterio.open(image) as src, rasterio.open(mask) as dst:
                    self.assertEqual(dst.count, 1)
                    self.assertEqual(dst.dtypes, ("uint8",))
                    self.assertEqual(dst.crs, src.crs)
                    self.assertEqual(dst.transform, src.transform)
                    self.assertEqual(dst.nodata, 0 if src.nodata == 0 else None)
                    result = dst.read(1)
                    if data.dtype == np.uint8:
                        expected = np.where(src.read(1) > 127, 255, 0)
                        np.testing.assert_array_equal(result, expected)
                self.assertEqual(np.unique(result).tolist(), [0, 255])

    def test_generate_masks_tiled_jpeg_source(self):
        """SamGeo3 can save the mask of a YCbCr JPEG image."""
        from samgeo.samgeo3 import SamGeo3

        model = SamGeo3.__new__(SamGeo3)
        model.backend = "transformers"

        def generate_masks(prompt, **kwargs):
            model.masks = [np.ones((model.image_height, model.image_width))]

        model.generate_masks = generate_masks

        with tempfile.TemporaryDirectory() as tmpdir:
            image = os.path.join(tmpdir, "image.tif")
            mask = os.path.join(tmpdir, "mask.tif")
            data = np.full((3, 64, 96), 100, dtype=np.uint8)
            self._write_image(image, data, compress="jpeg", photometric="ycbcr")
            model.generate_masks_tiled(
                image, "tree", mask, tile_size=128, overlap=0, verbose=False
            )
            with rasterio.open(mask) as dst:
                self.assertEqual(dst.dtypes, ("uint32",))
                np.testing.assert_array_equal(dst.read(1), np.ones((64, 96)))
