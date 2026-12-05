"""Chart-free white balance: reference surface and illuminant estimate (OD-B).

Oracle: the same reflectances rendered under a neutral light of the same luminance. A von
Kries correction of a diagonal light, and a Bradford correction of a Bradford-adapted light,
must give that rendering back (up to quantisation); the neutral reference must end neutral.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from aiimagekit.color import (
    ACCURACY_NOTE,
    Adaptation,
    ColorCorrection,
    CorrectionModel,
    apply_correction,
    bgr_u8_to_lab,
    correction_matrix,
    delta_e_2000,
    white_balance,
)
from aiimagekit.core import InvalidImageError, InvalidParameterError, Verdict

from .color_scenes import (
    SRGB_TO_XYZ,
    XYZ_A,
    angle_deg,
    bradford_rgb,
    d65_xyz,
    from_image,
    single_colour_scene,
    symmetric_scene,
    to_image,
)

WARM = np.array([1.0, 0.75, 0.45])
CARD = (10, 10, 30, 30)  # x, y, w, h of the grey card in ``_with_card``
LUMA = SRGB_TO_XYZ[1]


def _with_card(refl: np.ndarray, level: float = 0.45) -> np.ndarray:
    out = refl.copy()
    x, y, w, h = CARD
    out[y : y + h, x : x + w] = level
    return out


def _mean_de(a: np.ndarray, b: np.ndarray) -> float:
    return float(delta_e_2000(bgr_u8_to_lab(a), bgr_u8_to_lab(b)).mean())


# ----------------------------------------------------------------------------- the maps


@pytest.mark.parametrize("adaptation", list(Adaptation))
def test_map_sends_the_light_to_neutral_of_same_luminance(adaptation: Adaptation) -> None:
    for w in (WARM, np.array([0.3, 0.6, 0.9]), np.array([2.0, 2.0, 2.0])):
        m = correction_matrix(w, adaptation)
        y = float(LUMA @ w)
        assert np.allclose(m @ w, y * np.ones(3), atol=1e-12)


def test_von_kries_is_diagonal_and_bradford_is_not() -> None:
    vk = correction_matrix(WARM, "von_kries")
    bf = correction_matrix(WARM, "bradford")
    assert np.count_nonzero(vk - np.diag(np.diag(vk))) == 0
    assert np.abs(bf - np.diag(np.diag(bf))).max() > 0.01


def test_bradford_of_d65_is_identity() -> None:
    assert np.allclose(correction_matrix(np.ones(3), "bradford"), np.eye(3), atol=1e-12)


def test_bradford_inverts_a_hand_computed_d65_to_a_adaptation() -> None:
    fwd = bradford_rgb(d65_xyz(), XYZ_A)  # test-side construction
    light = fwd @ np.ones(3)
    back = correction_matrix(light, "bradford")
    # back @ fwd must be a multiple of the identity (luminance scale only).
    prod = back @ fwd
    assert np.allclose(prod / prod[1, 1], np.eye(3), atol=1e-9)


def test_bad_white_is_refused() -> None:
    with pytest.raises(InvalidParameterError):
        correction_matrix([1.0, 0.0, 1.0], "von_kries")


# ----------------------------------------------------------------------------- reference surface


def test_reference_surface_removes_a_diagonal_cast() -> None:
    refl = _with_card(symmetric_scene())
    img = to_image(refl * WARM)
    res = white_balance(img, reference_region=CARD)
    assert res.verdict is Verdict.PASS, res.warnings
    assert res.applied
    assert res.source == "reference_surface"
    assert res.cast_before is not None
    assert res.cast_after is not None
    assert res.cast_before.chroma > 15
    assert res.cast_after.chroma < 0.5
    assert angle_deg(res.illuminant, WARM) < 0.2
    # Whole image: the scene under a neutral light of the same luminance.
    assert res.image is not None
    truth = to_image(refl * float(LUMA @ WARM))
    assert _mean_de(res.image, truth) < 0.6
    assert _mean_de(img, truth) > 8


def test_reference_surface_with_bradford_recovers_illuminant_a() -> None:
    fwd = bradford_rgb(d65_xyz(), XYZ_A)
    fwd = fwd * (0.6 / (fwd @ np.ones(3)).max())
    refl = _with_card(symmetric_scene(2, block=16))
    lin = refl @ fwd.T
    keep = (lin > 0.002).all(axis=2)  # the few out-of-gamut pixels are left out of the check
    img = to_image(lin)
    bf = white_balance(img, reference_region=CARD, adaptation="bradford")
    vk = white_balance(img, reference_region=CARD, adaptation="von_kries")
    assert bf.image is not None
    assert vk.image is not None
    k = float(LUMA @ (fwd @ np.ones(3)))
    truth = to_image(refl * k)
    de_bf = float(delta_e_2000(bgr_u8_to_lab(bf.image), bgr_u8_to_lab(truth))[keep].mean())
    de_vk = float(delta_e_2000(bgr_u8_to_lab(vk.image), bgr_u8_to_lab(truth))[keep].mean())
    # Both neutralise the card; Bradford also gets the colours right, von Kries does not.
    assert bf.cast_after is not None
    assert vk.cast_after is not None
    assert bf.cast_after.chroma < 0.5
    assert vk.cast_after.chroma < 0.5
    assert de_bf < 0.6
    assert de_vk > 1.5 * de_bf


def test_white_balance_is_idempotent() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM)
    once = white_balance(img, reference_region=CARD)
    assert once.image is not None
    twice = white_balance(once.image, reference_region=CARD)
    assert twice.gains is not None
    assert np.abs(twice.gains - 1.0).max() < 0.01
    assert twice.cast_before is not None
    assert twice.cast_before.chroma < 0.5
    assert twice.image is not None
    assert np.abs(twice.image.astype(int) - once.image.astype(int)).max() <= 2


def test_round_trip_through_the_inverse() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM)
    res = white_balance(img, reference_region=CARD, adaptation="bradford")
    assert res.correction is not None
    assert res.image is not None
    inv = ColorCorrection(CorrectionModel.MATRIX, np.linalg.inv(res.correction.coefficients))
    back = apply_correction(res.image, inv)
    # Pixels the correction clipped (0 or 255 in a channel) cannot come back.
    ok = ((res.image > 0) & (res.image < 255)).all(axis=2)
    assert ok.mean() > 0.9
    assert np.abs(back.astype(int) - img.astype(int))[ok].max() <= 2


def test_sixteen_bit_reference() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM, depth=16)
    res = white_balance(img, reference_region=CARD)
    assert res.image is not None
    assert res.image.dtype == np.uint16
    assert res.cast_after is not None
    assert res.cast_after.chroma < 0.05
    truth = _with_card(symmetric_scene()) * float(LUMA @ WARM)
    assert np.abs(from_image(res.image) - truth).max() < 1e-3


def test_mask_and_box_references_agree() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM)
    mask = np.zeros(img.shape[:2], dtype=bool)
    x, y, w, h = CARD
    mask[y : y + h, x : x + w] = True
    a = white_balance(img, reference_region=CARD)
    b = white_balance(img, reference_region=mask)
    assert a.image is not None
    assert b.image is not None
    assert np.array_equal(a.image, b.image)


def test_clipped_reference_is_flagged_or_refused() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM)
    x, y, w, h = CARD
    part = img.copy()
    part[y : y + 5, x : x + w] = 255
    res = white_balance(part, reference_region=CARD)
    assert res.verdict is Verdict.FAIL
    assert any("clipped" in s for s in res.warnings)
    full = img.copy()
    full[y : y + h, x : x + w] = 255
    res = white_balance(full, reference_region=CARD)
    assert res.verdict is Verdict.NOT_MEASURED
    assert not res.applied
    assert res.correction is None


def test_non_uniform_reference_is_flagged() -> None:
    img = to_image(symmetric_scene() * WARM)
    res = white_balance(img, reference_region=(10, 10, 60, 60))  # coloured blocks
    assert res.verdict is Verdict.FAIL
    assert any("uniform" in s for s in res.warnings)


def test_too_small_reference_is_an_error() -> None:
    img = to_image(symmetric_scene())
    with pytest.raises(InvalidParameterError):
        white_balance(img, reference_region=(0, 0, 5, 5))


def test_out_of_gamut_is_reported() -> None:
    # A strong cast corrected with Bradford sends saturated colours outside the sRGB gamut.
    img = to_image(_with_card(symmetric_scene()) * np.array([1.0, 0.35, 0.08]))
    res = white_balance(img, reference_region=CARD, adaptation="bradford")
    assert any("out of gamut" in s for s in res.warnings)
    mild = white_balance(to_image(_with_card(symmetric_scene()) * WARM), reference_region=CARD)
    assert not any("out of gamut" in s for s in mild.warnings)


# ----------------------------------------------------------------------------- estimate path


@pytest.mark.parametrize("method", ["grey_world", "white_patch", "shades_of_grey", "grey_edge"])
def test_estimate_path_neutralises_a_scene_that_fits(method: str) -> None:
    refl = symmetric_scene()
    img = to_image(refl * WARM)
    res = white_balance(img, method=method)
    assert res.verdict is Verdict.PASS, res.warnings
    assert res.source == method
    assert res.image is not None
    resid = next(m for m in res.measurements if m.name == "white_balance.residual_angle_deg")
    assert resid.value is not None
    assert resid.value < 0.3
    assert res.cast_before is not None
    assert res.cast_before.chroma > 15
    truth = to_image(refl * float(LUMA @ WARM))
    assert _mean_de(res.image, truth) < 0.6


def test_estimate_path_does_not_apply_on_a_single_colour_scene() -> None:
    img = to_image(single_colour_scene())
    res = white_balance(img, method="grey_world")
    assert not res.applied
    assert res.verdict is Verdict.FAIL
    assert any("not applied" in s for s in res.warnings)
    forced = white_balance(img, method="grey_world", force=True)
    assert forced.applied
    assert any("force=True" in s for s in forced.warnings)


def test_estimate_path_refused_on_black() -> None:
    res = white_balance(np.zeros((32, 32, 3), dtype=np.uint8))
    assert res.verdict is Verdict.NOT_MEASURED
    assert res.correction is None
    assert res.estimate is not None


def test_large_image_is_processed_in_strips() -> None:
    refl = np.tile(_with_card(symmetric_scene()), (4, 1, 1))  # 448 rows > one strip
    img = to_image(refl * WARM)
    res = white_balance(img, reference_region=CARD)
    assert res.image is not None
    truth = to_image(refl * float(LUMA @ WARM))
    assert _mean_de(res.image, truth) < 0.6


def test_result_dict_is_relative_and_serialisable() -> None:
    img = to_image(_with_card(symmetric_scene()) * WARM)
    d = json.loads(json.dumps(white_balance(img, reference_region=CARD).to_dict()))
    assert d["accuracy"] == ACCURACY_NOTE
    assert d["applied"] is True
    assert "image" not in d
    assert d["correction"]["model"] == "matrix"
    assert set(d["cast_before"]) == {"L", "a", "b", "C"}


def test_bad_inputs() -> None:
    img = to_image(symmetric_scene())
    with pytest.raises(InvalidImageError):
        white_balance(img.astype(np.int32))
    with pytest.raises(ValueError, match="nope"):
        white_balance(img, adaptation="nope")
