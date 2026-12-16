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
