"""The enhancement pipeline (aiimagekit.enhance.enhance): order, records, options."""

from __future__ import annotations

import json

import numpy as np
import pytest

from aiimagekit.core import InvalidImageError, InvalidParameterError
from aiimagekit.enhance import ORDER, correct_exposure, denoise, enhance

from .color_scenes import single_colour_scene, symmetric_scene, to_image
from .synth import add_noise

WARM = np.array([1.0, 0.75, 0.45])
CARD = (10, 10, 30, 30)  # x, y, w, h of a neutral card


def _scene(gain: float = 0.35, light: np.ndarray = WARM, sigma: float = 6.0) -> np.ndarray:
    """Dark, noisy scene under a coloured light, with a neutral card at ``CARD``."""
    refl = symmetric_scene()
    x, y, w, h = CARD
    refl[y : y + h, x : x + w] = 0.45
    return add_noise(to_image(refl * light * gain), sigma, seed=5)


def _card_chroma(bgr: np.ndarray) -> float:
    x, y, w, h = CARD
    patch = bgr[y + 4 : y + h - 4, x + 4 : x + w - 4].reshape(-1, 3).astype(np.float64)
    mean = patch.mean(axis=0)
    return float(mean.max() - mean.min())


def test_defaults_run_denoise_then_exposure() -> None:
    img = _scene()
    r = enhance(img)
    assert [s.operation for s in r.steps] == ["denoise", "exposure"]
    assert [s.method for s in r.steps] == ["nl_means", "gamma_auto"]
    assert r.after.noise_sigma < r.before.noise_sigma
    assert r.after.mean_luma > r.before.mean_luma


def test_pipeline_equals_the_steps_run_by_hand() -> None:
    img = _scene()
    r = enhance(img, denoise="bilateral", exposure={"method": "stretch", "low_percentile": 2})
    by_hand = correct_exposure(
        denoise(img, method="bilateral").image, method="stretch", low_percentile=2
    )
    assert r.image.tobytes() == by_hand.image.tobytes()
    assert r.params["exposure"]["low_percentile"] == 2


def test_fixed_order_and_chained_records() -> None:
    img = _scene()
    r = enhance(
        img,
        exposure="clahe",
        denoise={"strength": 8.0},
        white_balance={"reference_region": CARD},
    )
    assert ORDER == ("white_balance", "denoise", "exposure")
    assert tuple(s.operation for s in r.steps) == ORDER
    assert all(s.applied for s in r.steps)
    assert r.before == r.steps[0].before
    assert r.after == r.steps[-1].after
    for a, b in zip(r.steps, r.steps[1:], strict=False):
        assert a.after == b.before
    wb = r.steps[0]
    assert wb.method == "reference_surface"
    assert wb.params["cast_after_chroma"] < wb.params["cast_before_chroma"]
    assert wb.params["accuracy"]
    assert r.params["denoise"]["h"] == 8.0
    d = r.to_dict()
    json.dumps(d)
    assert [s["operation"] for s in d["steps"]] == list(ORDER)


def test_white_balance_removes_the_cast() -> None:
    img = _scene(gain=0.8, sigma=0.0)
    r = enhance(img, white_balance={"reference_region": CARD}, denoise=False, exposure=False)
    assert _card_chroma(img) > 30
    assert _card_chroma(r.image) < 3


def test_unreliable_white_balance_is_recorded_not_applied() -> None:
    img = to_image(single_colour_scene())
    r = enhance(img, white_balance=True, denoise=False, exposure=False)
    (step,) = r.steps
    assert step.operation == "white_balance"
    assert not step.applied
    assert step.note.startswith("not applied")
    assert not r.applied
    assert np.array_equal(r.image, img)
    forced = enhance(img, white_balance={"force": True}, denoise=False, exposure=False)
    assert forced.steps[0].applied


def test_nothing_requested_returns_a_copy() -> None:
    img = _scene()
    r = enhance(img, denoise=False, exposure=None)
    assert r.steps == ()
    assert not r.applied
    assert np.array_equal(r.image, img)
    assert not np.shares_memory(r.image, img)
    assert r.before == r.after


def test_deterministic_and_input_untouched() -> None:
    img = _scene()
    keep = img.copy()
    opts = {"white_balance": "grey_world", "denoise": True, "exposure": "stretch"}
    a = enhance(img, **opts)  # type: ignore[arg-type]
    b = enhance(img.copy(), **opts)  # type: ignore[arg-type]
    assert a.image.tobytes() == b.image.tobytes()
    assert a.to_dict() == b.to_dict()
    assert np.array_equal(img, keep)
    assert a.image.shape == img.shape
    assert a.image.dtype == np.uint8


def test_gray_input() -> None:
    gray = _scene()[:, :, 1]
    r = enhance(gray)
    assert r.image.shape == (*gray.shape, 3)


def test_bgra_is_refused() -> None:
    with pytest.raises(InvalidImageError):
        enhance(np.zeros((16, 16, 4), np.uint8))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"denoise": 3},
        {"exposure": 1.5},
        {"white_balance": ["grey_world"]},
        {"denoise": {"radius": 3}},
        {"exposure": {"image": None}},
        {"white_balance": {"reference": CARD}},
        {"denoise": "median"},
        {"exposure": "equalize"},
        {"white_balance": "magic"},
    ],
)
def test_invalid_options_are_refused(kwargs: dict[str, object]) -> None:
    with pytest.raises(InvalidParameterError):
        enhance(_scene(), **kwargs)  # type: ignore[arg-type]


def test_analyze_never_enhances() -> None:
    """Enhancement is an explicit, separate call: the analysis facade does not use it."""
    import ast
    from pathlib import Path

    import aiimagekit

    pkg = Path(aiimagekit.__file__).resolve().parent
    for name in ("analyze.py", "evaluate.py"):
        tree = ast.parse((pkg / name).read_text("utf-8"))
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not any("enhance" in m for m in mods), name


def test_output_does_not_depend_on_the_thread_count() -> None:
    import cv2

    img = _scene()
    before = cv2.getNumThreads()
    try:
        outs = []
        for n in (1, 3):
            cv2.setNumThreads(n)
            outs.append(enhance(img, white_balance="grey_world", exposure="clahe").image)
    finally:
        cv2.setNumThreads(before)
    assert outs[0].tobytes() == outs[1].tobytes()
