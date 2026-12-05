"""Chart-free illuminant estimation (OD-B).

Oracles: scenes rendered under a *known* light (tests/color_scenes.py), angular error written
out independently, hand-computed summary statistics. Each method is judged on a scene that
satisfies its assumption; scenes that violate every assumption must be flagged or refused.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from aiimagekit.color import (
    ACCURACY_NOTE,
    IlluminantMethod,
    IlluminantParams,
    angular_error_deg,
    angular_error_stats,
    estimate_all,
    estimate_illuminant,
    method_spread_deg,
    reproduction_angular_error_deg,
)
from aiimagekit.core import InvalidImageError, InvalidParameterError, Verdict

from .color_scenes import (
    XYZ_A,
    angle_deg,
    bradford_rgb,
    d65_xyz,
    dominant_colour_scene,
    single_colour_scene,
    symmetric_scene,
    to_image,
)

LIGHTS = {
    "warm": np.array([1.0, 0.8, 0.5]),
    "cool": np.array([0.6, 0.85, 1.0]),
    "green": np.array([0.9, 1.0, 0.7]),
    "neutral": np.array([1.0, 1.0, 1.0]),
}
METHODS = list(IlluminantMethod)
# Recovery angular error limits on the symmetric scene (assumptions hold exactly; the error
# left is 8-bit quantisation). Measured worst values: grey-world 0.06, white-patch 0.17,
# shades-of-grey 0.03, grey-edge 0.04 degrees.
LIMIT_8BIT = {
    IlluminantMethod.GREY_WORLD: 0.15,
    IlluminantMethod.WHITE_PATCH: 0.3,
    IlluminantMethod.SHADES_OF_GREY: 0.1,
    IlluminantMethod.GREY_EDGE: 0.1,
}


# ----------------------------------------------------------------------------- error metrics


def test_angular_error_hand_values() -> None:
    assert float(angular_error_deg([1, 0, 0], [0, 1, 0])) == pytest.approx(90.0)
    assert float(angular_error_deg([1, 1, 0], [1, 0, 0])) == pytest.approx(45.0)
    assert float(angular_error_deg([2, 4, 6], [1, 2, 3])) == pytest.approx(0.0, abs=1e-6)
    a = np.array([[1, 0, 0], [1, 1, 1]])
    b = np.array([[0, 0, 1], [1, 1, 0]])
    expected = [90.0, math.degrees(math.acos(2 / (math.sqrt(3) * math.sqrt(2))))]
    assert np.allclose(angular_error_deg(a, b), expected)


def test_reproduction_error_hand_value() -> None:
    # truth / estimate = (1, 1, 0.5); its angle to (1, 1, 1):
    cos = 2.5 / (1.5 * math.sqrt(3))
    got = float(reproduction_angular_error_deg([1, 1, 2], [1, 1, 1]))
    assert got == pytest.approx(math.degrees(math.acos(cos)))
    assert float(reproduction_angular_error_deg([0.3, 0.5, 0.9], [0.3, 0.5, 0.9])) == 0.0


def test_error_stats_hand_values() -> None:
    s = angular_error_stats([8, 1, 7, 2, 6, 3, 5, 4])
    # numpy linear quartiles of 1..8: Q1 2.75, Q2 4.5, Q3 6.25.
    assert s["mean"] == 4.5
    assert s["median"] == 4.5
    assert s["trimean"] == pytest.approx((2.75 + 9.0 + 6.25) / 4)
    assert s["best25"] == 1.5
    assert s["worst25"] == 7.5
    assert s["max"] == 8.0
    with pytest.raises(InvalidParameterError):
        angular_error_stats([])


# ----------------------------------------------------------------------------- recovery


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("light", sorted(LIGHTS))
def test_recovers_known_light_8bit(method: IlluminantMethod, light: str) -> None:
    e = LIGHTS[light]
    img = to_image(symmetric_scene() * e)
    est = estimate_illuminant(img, method)
    assert est.verdict is Verdict.PASS, est.warnings
    assert est.illuminant is not None
    assert np.linalg.norm(est.illuminant) == pytest.approx(1.0)
    assert angle_deg(est.illuminant, e) <= LIMIT_8BIT[method]


@pytest.mark.parametrize("method", METHODS)
def test_recovers_known_light_16bit(method: IlluminantMethod) -> None:
    e = LIGHTS["warm"]
    est = estimate_illuminant(to_image(symmetric_scene(3) * e, depth=16), method)
    assert est.illuminant is not None
    assert angle_deg(est.illuminant, e) <= 0.01


def test_illuminant_a_by_bradford() -> None:
    """Scene adapted D65 -> A with a full 3x3 (not diagonal): estimates point at A."""
    m = bradford_rgb(d65_xyz(), XYZ_A)
    m = m * (0.5 / (m @ np.ones(3)).max())
    lin = symmetric_scene(5) @ m.T
    # A few saturated blues fall just outside the sRGB gamut under A: clip them (< 5 %).
    assert (lin <= 0).any(axis=2).mean() < 0.05
    assert lin.max() < 1
    lin = np.clip(lin, 0.002, 1.0)
    truth = m @ np.ones(3)  # the light: what a white reflector becomes
    errors = {}
    for method in METHODS:
        est = estimate_illuminant(to_image(lin), method)
        assert est.illuminant is not None
        errors[method] = angle_deg(est.illuminant, truth)
        # Always much closer to A than to the D65 white of sRGB.
        assert errors[method] < angle_deg(est.illuminant, np.ones(3)) / 2
    assert angle_deg(truth, np.ones(3)) > 10
    # Grey-world is linear, so mean(M r) = M mean(r) and it stays exact; the others use
    # per-channel non-linear statistics, which a non-diagonal light makes unequal.
    # Measured: grey-world 0.10, white-patch 2.40, shades-of-grey 2.39, grey-edge 6.94 deg.
    assert errors[IlluminantMethod.GREY_WORLD] < 0.2
    assert errors[IlluminantMethod.WHITE_PATCH] < 3.0
    assert errors[IlluminantMethod.SHADES_OF_GREY] < 3.0
    assert errors[IlluminantMethod.GREY_EDGE] < 8.0


def test_white_patch_works_where_grey_world_fails() -> None:
    e = LIGHTS["cool"]
    img = to_image(dominant_colour_scene() * e)
    wp = estimate_illuminant(img, "white_patch", params=IlluminantParams(percentile=99.0))
    gw = estimate_illuminant(img, "grey_world")
    assert wp.illuminant is not None
    assert gw.illuminant is not None
    assert angle_deg(wp.illuminant, e) < 0.5
    assert angle_deg(gw.illuminant, e) > 10
    # The methods disagree strongly: the spread warns that an assumption is broken.
    spread = method_spread_deg(list(estimate_all(img).values()))
    assert spread is not None
    assert spread > 10


def test_methods_agree_when_all_assumptions_hold() -> None:
    img = to_image(symmetric_scene() * LIGHTS["green"])
    spread = method_spread_deg(list(estimate_all(img).values()))
    assert spread is not None
    assert spread < 0.5


def test_minkowski_p1_equals_grey_world() -> None:
    img = to_image(dominant_colour_scene(2) * LIGHTS["warm"])
    sog = estimate_illuminant(img, "shades_of_grey", params=IlluminantParams(p=1.0))
    gw = estimate_illuminant(img, "grey_world")
    assert sog.illuminant is not None
    assert gw.illuminant is not None
    assert np.allclose(sog.illuminant, gw.illuminant, atol=1e-12)


def test_percentile_100_is_max_rgb() -> None:
    img = to_image(dominant_colour_scene(4) * LIGHTS["green"])
    est = estimate_illuminant(img, "white_patch", params=IlluminantParams(percentile=100.0))
    lin = img[..., ::-1].astype(np.float64) / 255.0
    lin = np.where(lin <= 0.04045, lin / 12.92, ((lin + 0.055) / 1.055) ** 2.4)
    mx = lin.reshape(-1, 3).max(axis=0)
    assert est.illuminant is not None
    assert angle_deg(est.illuminant, mx) < 1e-5  # arccos resolution near 0


# ----------------------------------------------------------------------------- flags / refusals


@pytest.mark.parametrize("method", METHODS)
def test_single_colour_scene_is_flagged(method: IlluminantMethod) -> None:
    est = estimate_illuminant(to_image(single_colour_scene()), method)
    assert est.verdict is Verdict.FAIL
    assert not est.reliable
    assert any("single colour" in w for w in est.warnings)
    spread = next(m for m in est.measurements if m.name == "illuminant.chroma_spread")
    assert spread.verdict is Verdict.FAIL


@pytest.mark.parametrize("value", [0, 255])
def test_black_or_clipped_image_is_refused(value: int) -> None:
    est = estimate_illuminant(np.full((32, 32, 3), value, dtype=np.uint8))
    assert est.verdict is Verdict.NOT_MEASURED
    assert est.illuminant is None
    assert any("refused" in w for w in est.warnings)
    assert est.to_dict()["illuminant_rgb"] is None


def test_missing_channel_is_refused() -> None:
    lin = symmetric_scene() * np.array([1.0, 0.8, 0.0])
    est = estimate_illuminant(to_image(lin))
    assert est.illuminant is None
    assert any("channel" in w for w in est.warnings)


def test_clipping_is_flagged() -> None:
    lin = symmetric_scene() * LIGHTS["neutral"]
    img = to_image(lin)
    img[:, : img.shape[1] // 4] = 255  # a quarter clipped
    est = estimate_illuminant(img, "white_patch")
    clip = next(m for m in est.measurements if m.name == "illuminant.clipped_fraction")
    assert clip.value == pytest.approx(0.25, abs=0.01)
    assert est.verdict is Verdict.FAIL
    assert any("clipped" in w for w in est.warnings)


def test_grey_edge_refuses_a_smooth_image() -> None:
    ramp = np.tile(np.linspace(0.2, 0.6, 128), (128, 1))[..., None] * np.array([0.9, 0.7, 0.5])
    est = estimate_illuminant(to_image(ramp), "grey_edge")
    assert est.verdict is Verdict.NOT_MEASURED
    edge = next(m for m in est.measurements if m.name == "illuminant.edge_fraction")
    assert edge.verdict is Verdict.FAIL


# ----------------------------------------------------------------------------- inputs


def test_region_restricts_the_statistics() -> None:
    e = LIGHTS["warm"]
    good = symmetric_scene() * e
    bad = np.zeros_like(good)
    bad[...] = np.array([0.1, 0.7, 0.2])
    img = to_image(np.concatenate([good, bad], axis=0))
    h, w = good.shape[:2]
    whole = estimate_illuminant(img)
    by_box = estimate_illuminant(img, region=(0, 0, w, h))
    mask = np.zeros(img.shape[:2], dtype=bool)
    mask[:h] = True
    by_mask = estimate_illuminant(img, region=mask)
    assert whole.illuminant is not None
    assert by_box.illuminant is not None
    assert angle_deg(whole.illuminant, e) > 5
    assert angle_deg(by_box.illuminant, e) < LIMIT_8BIT[IlluminantMethod.GREY_WORLD]
    assert by_mask.illuminant is not None
    assert np.allclose(by_mask.illuminant, by_box.illuminant)


def test_uint8_and_uint16_agree() -> None:
    lin = symmetric_scene(7) * LIGHTS["cool"]
    a = estimate_illuminant(to_image(lin, 8), "shades_of_grey")
    b = estimate_illuminant(to_image(lin, 16), "shades_of_grey")
    assert a.illuminant is not None
    assert b.illuminant is not None
    assert angle_deg(a.illuminant, b.illuminant) < 0.1


def test_decimation_keeps_accuracy_on_large_images() -> None:
    e = LIGHTS["green"]
    lin = np.tile(symmetric_scene(), (6, 3, 1))  # 672 x 1008
    img = to_image(lin * e)
    est = estimate_illuminant(img, params=IlluminantParams(max_pixels=50_000))
    assert any("every" in w for w in est.warnings)
    assert est.illuminant is not None
    assert angle_deg(est.illuminant, e) < 0.3


def test_gray_input_is_neutral_but_flagged() -> None:
    gray = to_image(np.repeat(symmetric_scene()[..., :1], 3, axis=2))[..., 0]
    est = estimate_illuminant(gray)
    assert est.illuminant is not None
    assert angle_deg(est.illuminant, np.ones(3)) < 1e-6
    assert est.verdict is Verdict.FAIL  # no colour at all: cannot tell scene from light


def test_bad_inputs() -> None:
    img = to_image(symmetric_scene())
    with pytest.raises(InvalidImageError):
        estimate_illuminant(img.astype(np.float32))
    with pytest.raises(InvalidImageError):
        estimate_illuminant(img[:4, :4])
    with pytest.raises(ValueError, match="nope"):
        estimate_illuminant(img, "nope")
    for params in (
        IlluminantParams(percentile=0.0),
        IlluminantParams(p=0.5),
        IlluminantParams(sigma=0.0),
    ):
        with pytest.raises(InvalidParameterError):
            estimate_illuminant(img, params=params)


def test_result_is_labelled_relative_and_serialisable() -> None:
    est = estimate_illuminant(to_image(symmetric_scene() * LIGHTS["warm"]), "grey_edge")
    d = json.loads(json.dumps(est.to_dict()))
    assert d["accuracy"] == ACCURACY_NOTE
    assert "relative" in d["accuracy"]
    assert "chart" in d["accuracy"]
    assert d["method"] == "grey_edge"
    assert sum(d["chromaticity_rgb"]) == pytest.approx(1.0, abs=1e-5)
    assert {m["name"] for m in d["measurements"]} == {
        "illuminant.clipped_fraction",
        "illuminant.edge_fraction",
        "illuminant.chroma_spread",
    }
