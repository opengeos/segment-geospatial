"""Tests for SamGeo2's per-model autocast handling."""

from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from samgeo import samgeo2  # noqa: E402


def _bare_model(dtype):
    """Build a SamGeo2 without loading weights.

    Args:
        dtype: The autocast dtype to store on the model, or None.

    Returns:
        SamGeo2: A model with only the autocast attribute set.
    """
    model = samgeo2.SamGeo2.__new__(samgeo2.SamGeo2)
    model._autocast_dtype = dtype
    return model


@pytest.fixture
def fake_autocast(monkeypatch):
    """Replace torch.autocast in samgeo2 with a recorder that works without a GPU.

    Returns:
        list: The stack of active autocast dtypes, innermost last.
    """
    active = []

    class _FakeAutocast:
        def __init__(self, device_type, dtype):
            assert device_type == "cuda"
            self.dtype = dtype

        def __enter__(self):
            active.append(self.dtype)

        def __exit__(self, *exc):
            active.pop()

    monkeypatch.setattr(samgeo2.torch, "autocast", _FakeAutocast)
    return active


def test_model_autocast_is_scoped_to_the_call(fake_autocast):
    """Autocast is on inside a wrapped method and off again afterwards."""
    model = _bare_model(torch.float16)

    @samgeo2._with_model_autocast
    def forward(self):
        return list(fake_autocast)

    assert forward(model) == [torch.float16]
    assert fake_autocast == []


def test_two_models_keep_their_own_dtype(fake_autocast):
    """Each model uses its own dtype, whichever was created last."""
    ampere, turing = _bare_model(torch.bfloat16), _bare_model(torch.float16)

    @samgeo2._with_model_autocast
    def dtype_of(self):
        return fake_autocast[-1]

    assert dtype_of(ampere) == torch.bfloat16
    assert dtype_of(turing) == torch.float16
    assert dtype_of(ampere) == torch.bfloat16


def test_no_autocast_without_a_dtype(fake_autocast):
    """An explicit device (no stored dtype) runs without autocast, as before."""
    model = _bare_model(None)

    @samgeo2._with_model_autocast
    def active(self):
        return list(fake_autocast)

    assert active(model) == []


def test_iter_with_model_autocast_only_covers_each_step(fake_autocast):
    """Video propagation computes under autocast but yields outside it."""
    model = _bare_model(torch.float16)

    def frames():
        for i in range(3):
            yield i, list(fake_autocast)

    out = [
        (i, inside, list(fake_autocast))
        for i, inside in model._iter_with_model_autocast(frames())
    ]
    assert out == [(i, [torch.float16], []) for i in range(3)]


def test_init_picks_dtype_only_when_choosing_the_device(monkeypatch):
    """SamGeo2 asks choose_device not to enter a session-wide autocast."""
    choose = mock.Mock(return_value=torch.device("cuda"))
    monkeypatch.setattr(samgeo2.common, "choose_device", choose)
    monkeypatch.setattr(
        samgeo2.common, "get_autocast_dtype", mock.Mock(return_value=torch.float16)
    )
    predictor = mock.Mock()
    sam2_pkg = {
        "sam2": mock.Mock(),
        "sam2.automatic_mask_generator": mock.Mock(),
        "sam2.sam2_image_predictor": mock.Mock(SAM2ImagePredictor=predictor),
        "sam2.sam2_video_predictor": mock.Mock(),
    }
    with mock.patch.dict("sys.modules", sam2_pkg):
        model = samgeo2.SamGeo2(automatic=False)
        explicit = samgeo2.SamGeo2(automatic=False, device="cuda")

    assert choose.call_args.kwargs["enable_autocast"] is False
    assert model._autocast_dtype == torch.float16
    assert explicit._autocast_dtype is None


def test_init_with_local_checkpoint(tmp_path):
    """SamGeo2 loads a local checkpoint via build_sam2 when checkpoint is provided."""
    ckpt = tmp_path / "finetuned_sam2.pt"
    ckpt.write_bytes(b"fake")

    fake_sam_model = mock.Mock()
    build_sam2_mock = mock.Mock(return_value=fake_sam_model)
    build_video_mock = mock.Mock(return_value="video-pred")
    auto_cls = mock.Mock(return_value="auto-gen")
    pred_cls = mock.Mock(return_value="img-pred")

    sam2_pkg = {
        "sam2": mock.Mock(),
        "sam2.automatic_mask_generator": mock.Mock(SAM2AutomaticMaskGenerator=auto_cls),
        "sam2.sam2_image_predictor": mock.Mock(SAM2ImagePredictor=pred_cls),
        "sam2.sam2_video_predictor": mock.Mock(),
        "sam2.build_sam": mock.Mock(
            HF_MODEL_ID_TO_FILENAMES={
                "facebook/sam2-hiera-tiny": (
                    "configs/sam2/sam2_hiera_t.yaml",
                    "sam2_hiera_tiny.pt",
                ),
            },
            build_sam2=build_sam2_mock,
            build_sam2_video_predictor=build_video_mock,
        ),
    }

    with mock.patch.dict("sys.modules", sam2_pkg):
        auto_model = samgeo2.SamGeo2(
            model_id="sam2-hiera-tiny",
            device="cpu",
            automatic=True,
            checkpoint=str(ckpt),
        )
        pred_model = samgeo2.SamGeo2(
            model_id="sam2-hiera-tiny",
            device="cpu",
            automatic=False,
            checkpoint=str(ckpt),
        )
        video_model = samgeo2.SamGeo2(
            model_id="sam2-hiera-tiny",
            device="cpu",
            video=True,
            checkpoint=str(ckpt),
        )

    assert auto_model.checkpoint == str(ckpt)
    assert auto_model.mask_generator == "auto-gen"
    assert pred_model.predictor == "img-pred"
    assert video_model.predictor == "video-pred"
    assert build_sam2_mock.call_count == 2
    assert build_sam2_mock.call_args.kwargs["ckpt_path"] == str(ckpt)
    build_video_mock.assert_called_once()


def test_init_with_missing_checkpoint_raises(tmp_path):
    """SamGeo2 raises FileNotFoundError when a non-existent checkpoint is given."""
    sam2_pkg = {
        "sam2": mock.Mock(),
        "sam2.automatic_mask_generator": mock.Mock(),
        "sam2.sam2_image_predictor": mock.Mock(),
        "sam2.sam2_video_predictor": mock.Mock(),
    }
    with mock.patch.dict("sys.modules", sam2_pkg), pytest.raises(FileNotFoundError):
        samgeo2.SamGeo2(
            model_id="sam2-hiera-tiny",
            device="cpu",
            checkpoint=str(tmp_path / "does_not_exist.pt"),
        )


def test_save_masks_erosion_kernel_erodes_all_sides():
    """SamGeo2.save_masks builds a 2D kernel from erosion_kernel tuples."""
    import numpy as np

    seg = np.zeros((9, 9), dtype=bool)
    seg[1:8, 1:8] = True

    model = _bare_model(None)
    model.source = None
    model.image = np.zeros((9, 9, 3), dtype=np.uint8)
    model.masks = [{"segmentation": seg, "area": int(seg.sum())}]

    model.save_masks(unique=False, erosion_kernel=None, mask_multiplier=1)
    expected_none = np.zeros((9, 9), dtype=np.uint8)
    expected_none[1:8, 1:8] = 1
    np.testing.assert_array_equal(model.objects, expected_none)

    model.save_masks(unique=False, erosion_kernel=(3, 3), mask_multiplier=1)
    expected_3 = np.zeros((9, 9), dtype=np.uint8)
    expected_3[2:7, 2:7] = 1
    np.testing.assert_array_equal(model.objects, expected_3)

    model.save_masks(unique=False, erosion_kernel=(5, 5), mask_multiplier=1)
    expected_5 = np.zeros((9, 9), dtype=np.uint8)
    expected_5[3:6, 3:6] = 1
    np.testing.assert_array_equal(model.objects, expected_5)

    model.save_masks(
        unique=False,
        erosion_kernel=np.ones((3, 3), dtype=np.uint8),
        mask_multiplier=1,
    )
    np.testing.assert_array_equal(model.objects, expected_3)


def test_save_masks_erosion_supports_uint32_mask_count():
    """SamGeo2.save_masks erodes cleanly when len(masks) >= 65535 selects uint32."""
    import numpy as np

    class _LargeMaskList(list):
        def __len__(self):
            return 70000

    seg = np.zeros((9, 9), dtype=bool)
    seg[1:8, 1:8] = True

    model = _bare_model(None)
    model.source = None
    model.image = np.zeros((9, 9, 3), dtype=np.uint8)
    model.masks = _LargeMaskList([{"segmentation": seg, "area": int(seg.sum())}])

    model.save_masks(unique=False, erosion_kernel=(3, 3), mask_multiplier=1)
    expected = np.zeros((9, 9), dtype=np.uint32)
    expected[2:7, 2:7] = 1
    assert model.objects.dtype == np.uint32
    np.testing.assert_array_equal(model.objects, expected)
