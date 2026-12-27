#!/usr/bin/env python

"""Tests for `samgeo` package."""

import os
import unittest

from samgeo import common, samgeo


class TestSamgeo(unittest.TestCase):
    """Tests for `samgeo` package."""

    def setUp(self):
        """Set up test fixtures, if any."""
        bbox = [-122.1497, 37.6311, -122.1203, 37.6458]
        image = "satellite.tif"
        common.tms_to_geotiff(
            output=image, bbox=bbox, zoom=15, source="Satellite", overwrite=True
        )
        self.source = image

        out_dir = os.path.join(os.path.expanduser("~"), "Downloads")
        checkpoint = os.path.join(out_dir, "sam_vit_h_4b8939.pth")
        self.checkpoint = checkpoint

        sam = samgeo.SamGeo(
            model_type="vit_h",
            checkpoint=checkpoint,
            sam_kwargs=None,
        )

        self.sam = sam

    def tearDown(self):
        """Tear down test fixtures, if any."""

    def test_generate(self):
        """Test the automatic generation of masks and annotations."""
        sam = self.sam
        source = self.source

        sam.generate(source, output="masks.tif", foreground=True, unique=True)
        self.assertTrue(os.path.exists("masks.tif"))

        sam.show_anns(axis="off", alpha=1, output="annotations.tif")
        self.assertTrue(os.path.exists("annotations.tif"))

        sam.tiff_to_vector("masks.tif", "masks.gpkg")
        self.assertTrue(os.path.exists("masks.gpkg"))

    def test_predict(self):
        """Test the prediction of masks and annotations based on input prompts."""
        sam = samgeo.SamGeo(
            model_type="vit_h",
            checkpoint=self.checkpoint,
            automatic=False,
            sam_kwargs=None,
        )

        sam.set_image(self.source)
        point_coords = [[-122.1419, 37.6383]]
        sam.predict(
            point_coords, point_labels=1, point_crs="EPSG:4326", output="mask1.tif"
        )
        self.assertTrue(os.path.exists("mask1.tif"))

        point_coords = [
            [-122.1464, 37.6431],
            [-122.1449, 37.6415],
            [-122.1451, 37.6395],
        ]
        sam.predict(
            point_coords, point_labels=1, point_crs="EPSG:4326", output="mask2.tif"
        )
        self.assertTrue(os.path.exists("mask2.tif"))


class TestSamgeoBoxDispatch(unittest.TestCase):
    """SamGeo.predict sends one box to predict and several to predict_torch."""

    def setUp(self):
        """Create a small georeferenced raster and a SamGeo with a mock predictor."""
        import tempfile
        from unittest import mock

        import numpy as np
        import rasterio
        from rasterio.transform import from_origin

        self.tmpdir = tempfile.TemporaryDirectory()
        self.source = os.path.join(self.tmpdir.name, "image.tif")
        with rasterio.open(
            self.source,
            "w",
            driver="GTiff",
            height=100,
            width=200,
            count=1,
            dtype="uint8",
            crs="EPSG:32611",
            transform=from_origin(500000, 4000000, 10, 10),
        ) as dst:
            dst.write(np.zeros((1, 100, 200), dtype="uint8"))

        predictor = mock.MagicMock()
        predictor.predict.return_value = (None, None, None)
        predictor.predict_torch.return_value = (None, None, None)
        predictor.transform.apply_boxes_torch.side_effect = lambda boxes, size: boxes

        sam = samgeo.SamGeo.__new__(samgeo.SamGeo)
        sam.source = self.source
        sam.predictor = predictor
        sam.device = "cpu"
        sam.image = np.zeros((100, 200, 3), dtype="uint8")
        self.sam = sam
        self.predictor = predictor

    def tearDown(self):
        """Remove the temporary raster."""
        self.tmpdir.cleanup()

    def _predict(self, boxes, point_crs="EPSG:32611"):
        """Run SamGeo.predict with the given boxes."""
        self.sam.predict(boxes=boxes, point_crs=point_crs)

    def test_single_integer_box_in_raster_crs(self):
        """An integer map box in the raster CRS uses the NumPy predictor."""
        import numpy as np

        for boxes in (
            [500100, 3999300, 501500, 3999900],
            [[500100, 3999300, 501500, 3999900]],
        ):
            self.predictor.reset_mock()
            self._predict(boxes)
            self.predictor.predict.assert_called_once()
            self.predictor.predict_torch.assert_not_called()
            input_boxes = self.predictor.predict.call_args.args[2]
            self.assertIsInstance(input_boxes, np.ndarray)
            self.assertEqual(input_boxes.tolist(), [[10, 10, 150, 70]])

    def test_several_boxes_in_raster_crs(self):
        """Several boxes use the batched torch predictor."""
        import torch

        self._predict(
            [[500100, 3999300, 501500, 3999900], [500200, 3999200, 500400, 3999400]]
        )
        self.predictor.predict.assert_not_called()
        self.predictor.predict_torch.assert_called_once()
        input_boxes = self.predictor.predict_torch.call_args.kwargs["boxes"]
        self.assertIsInstance(input_boxes, torch.Tensor)
        self.assertEqual(input_boxes.shape, (2, 4))

    def test_single_pixel_box(self):
        """A pixel box without a CRS uses the NumPy predictor."""
        self._predict([10, 10, 150, 70], point_crs=None)
        self.predictor.predict.assert_called_once()
        self.predictor.predict_torch.assert_not_called()


class TestSamgeoErosionKernel(unittest.TestCase):
    """erosion_kernel erodes all sides of a mask, not just the top row."""

    def _make_square_mask(self, size=9, start=1, stop=8):
        import numpy as np

        seg = np.zeros((size, size), dtype=bool)
        seg[start:stop, start:stop] = True
        return seg

    def _make_sam(self, seg):
        import numpy as np

        sam = samgeo.SamGeo.__new__(samgeo.SamGeo)
        sam.source = None
        sam.image = np.zeros((seg.shape[0], seg.shape[1], 3), dtype=np.uint8)
        sam.masks = [{"segmentation": seg, "area": int(seg.sum())}]
        return sam

    def test_save_masks_erodes_all_sides_with_tuple_kernels(self):
        """(3, 3) removes a 1-px border and (5, 5) removes a 2-px border on all sides."""
        import numpy as np

        seg = self._make_square_mask(size=9, start=1, stop=8)  # 7x7 square
        sam = self._make_sam(seg)

        sam.save_masks(unique=False, erosion_kernel=None, mask_multiplier=1)
        expected_none = np.zeros((9, 9), dtype=np.uint8)
        expected_none[1:8, 1:8] = 1
        np.testing.assert_array_equal(sam.objects, expected_none)

        sam.save_masks(unique=False, erosion_kernel=(3, 3), mask_multiplier=1)
        expected_3 = np.zeros((9, 9), dtype=np.uint8)
        expected_3[2:7, 2:7] = 1
        np.testing.assert_array_equal(sam.objects, expected_3)

        sam.save_masks(unique=False, erosion_kernel=(5, 5), mask_multiplier=1)
        expected_5 = np.zeros((9, 9), dtype=np.uint8)
        expected_5[3:6, 3:6] = 1
        np.testing.assert_array_equal(sam.objects, expected_5)

        sam.save_masks(
            unique=False,
            erosion_kernel=np.ones((3, 3), dtype=np.uint8),
            mask_multiplier=1,
        )
        np.testing.assert_array_equal(sam.objects, expected_3)

        # Sparse non-uint8 kernel should normalize to uint8 and work with cv2.erode
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int64)
        sam.save_masks(unique=False, erosion_kernel=cross, mask_multiplier=1)
        np.testing.assert_array_equal(sam.objects, expected_3)

    def test_save_masks_erosion_supports_uint32_mask_count(self):
        """save_masks erodes cleanly when len(masks) >= 65535 selects uint32."""
        import numpy as np

        class _LargeMaskList(list):
            def __len__(self):
                return 70000

        seg = self._make_square_mask(size=9, start=1, stop=8)
        sam = self._make_sam(seg)
        sam.masks = _LargeMaskList(sam.masks)

        sam.save_masks(unique=False, erosion_kernel=(3, 3), mask_multiplier=1)
        expected = np.zeros((9, 9), dtype=np.uint32)
        expected[2:7, 2:7] = 1
        self.assertEqual(sam.objects.dtype, np.uint32)
        np.testing.assert_array_equal(sam.objects, expected)

    def test_call_erodes_all_sides_with_tuple_and_array_kernels(self):
        """SamGeo.__call__ handles default tuple, custom tuple, and ndarray kernels."""
        from unittest import mock

        import numpy as np

        seg = self._make_square_mask(size=9, start=1, stop=8)
        sam = samgeo.SamGeo.__new__(samgeo.SamGeo)
        sam.mask_generator = mock.MagicMock()
        sam.mask_generator.generate.return_value = [
            {"segmentation": seg, "area": int(seg.sum())}
        ]
        image = np.zeros((9, 9, 3), dtype=np.uint8)

        expected_3 = np.zeros((9, 9), dtype=np.uint8)
        expected_3[2:7, 2:7] = 1
        expected_5 = np.zeros((9, 9), dtype=np.uint8)
        expected_5[3:6, 3:6] = 1

        np.testing.assert_array_equal(sam(image, mask_multiplier=1), expected_3)
        np.testing.assert_array_equal(
            sam(image, erosion_kernel=(5, 5), mask_multiplier=1), expected_5
        )
        np.testing.assert_array_equal(
            sam(image, erosion_kernel=np.ones((3, 3), np.uint8), mask_multiplier=1),
            expected_3,
        )

    def test_hq_sam_erodes_all_sides(self):
        """hq_sam.SamGeo.save_masks and __call__ erode all sides for tuple kernels."""
        import importlib
        import sys
        from unittest import mock

        import numpy as np

        import samgeo as samgeo_pkg

        fake_hq = mock.MagicMock()
        fake_hq.SamPredictor = object
        previous = sys.modules.pop("samgeo.hq_sam", None)
        had_attr = hasattr(samgeo_pkg, "hq_sam")
        previous_attr = getattr(samgeo_pkg, "hq_sam", None)
        try:
            with mock.patch.dict(sys.modules, {"segment_anything_hq": fake_hq}):
                hq_sam = importlib.import_module("samgeo.hq_sam")
        finally:
            if previous is None:
                sys.modules.pop("samgeo.hq_sam", None)
            else:
                sys.modules["samgeo.hq_sam"] = previous
            if had_attr:
                samgeo_pkg.hq_sam = previous_attr
            elif hasattr(samgeo_pkg, "hq_sam"):
                delattr(samgeo_pkg, "hq_sam")

        seg = self._make_square_mask(size=9, start=1, stop=8)
        sam = hq_sam.SamGeo.__new__(hq_sam.SamGeo)
        sam.source = None
        sam.image = np.zeros((9, 9, 3), dtype=np.uint8)
        sam.masks = [{"segmentation": seg, "area": int(seg.sum())}]
        sam.mask_generator = mock.MagicMock()
        sam.mask_generator.generate.return_value = sam.masks

        expected_3 = np.zeros((9, 9), dtype=np.uint8)
        expected_3[2:7, 2:7] = 1
        expected_5 = np.zeros((9, 9), dtype=np.uint8)
        expected_5[3:6, 3:6] = 1

        sam.save_masks(unique=False, erosion_kernel=(3, 3), mask_multiplier=1)
        np.testing.assert_array_equal(sam.objects, expected_3)

        sam.save_masks(unique=False, erosion_kernel=(5, 5), mask_multiplier=1)
        np.testing.assert_array_equal(sam.objects, expected_5)

        np.testing.assert_array_equal(
            sam(sam.image, erosion_kernel=(3, 3), mask_multiplier=1), expected_3
        )
        np.testing.assert_array_equal(
            sam(sam.image, erosion_kernel=(5, 5), mask_multiplier=1), expected_5
        )
