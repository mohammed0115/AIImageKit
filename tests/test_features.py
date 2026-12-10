"""Classical image features (I3): fixed dimensions, names, normalisation, determinism and
known values on generated images."""

from __future__ import annotations

import numpy as np
import pytest

from aiimagekit import InvalidImageError, InvalidParameterError
from aiimagekit.features import (
    DEFAULT_FAMILIES,
    FEATURE_FAMILIES,
    check_families,
    extract_features,
    feature_names,
    feature_vector,
)

ALL = tuple(FEATURE_FAMILIES)


def stripes(kind: str, size: tuple[int, int] = (96, 64), period: int = 8) -> np.ndarray:
    """BGR stripes: ``h`` horizontal (rows change), ``v`` vertical (columns change)."""
    w, h = size
    y, x = np.mgrid[0:h, 0:w]
    on = ((y if kind == "h" else x) // (period // 2)) % 2 == 0
    out = np.zeros((h, w, 3), np.uint8)
    out[on] = (40, 160, 220)
    out[~on] = (200, 60, 30)
    return out


def test_family_dimensions_and_names() -> None:
    dims = {k: f.dims for k, f in FEATURE_FAMILIES.items()}
    assert dims == {"color": 24, "texture": 10, "edges": 10, "hog": 144, "size": 3}
    assert DEFAULT_FAMILIES == ("color", "texture", "edges", "hog")
    names = feature_names(ALL)
    assert len(names) == len(set(names)) == 191
    assert all(n.startswith("feat.") and n.count(".") == 2 for n in names)
    assert feature_names() == feature_names(DEFAULT_FAMILIES)
    assert names[0] == "feat.color.l_mean"
    assert "feat.hog.hog_143" in names
    assert "feat.texture.lbp_9" in names
    for fam in FEATURE_FAMILIES.values():
        assert fam.normalisation
        assert fam.description
        assert fam.columns == tuple(f"feat.{fam.name}.{n}" for n in fam.names)


@pytest.mark.parametrize("shape", [(1, 1, 3), (3, 500, 3), (7, 9), (480, 640, 3), (2000, 30, 3)])
def test_fixed_length_for_any_size(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(sum(shape))
    image = rng.integers(0, 256, shape, dtype=np.uint8)
    vec = feature_vector(image, ALL)
    assert vec.shape == (191,)
    assert vec.dtype == np.float64
    assert np.all(np.isfinite(vec))
    assert np.array_equal(vec, np.round(vec, 6))
    values = extract_features(image, ALL)
    assert list(values) == list(feature_names(ALL))
    assert list(values.values()) == vec.tolist()


def test_family_selection_order_and_errors() -> None:
    assert check_families(["hog", "color"]) == ("color", "hog")
    image = stripes("h")
    both = feature_vector(image, ["hog", "color"])
    assert np.array_equal(both[:24], feature_vector(image, ["color"]))
    assert np.array_equal(both[24:], feature_vector(image, ["hog"]))
    assert feature_vector(image, []).shape == (0,)
    with pytest.raises(InvalidParameterError, match="unknown"):
        check_families(["colour"])
    with pytest.raises(InvalidParameterError, match="repeat"):
        check_families(["hog", "hog"])
    with pytest.raises(InvalidParameterError, match="not one string"):
        check_families("hog")
    for bad in (
        np.zeros((4, 4, 3), np.float32),
        np.zeros((4, 4, 4), np.uint8),
        np.zeros((0, 4, 3), np.uint8),
    ):
        with pytest.raises(InvalidImageError):
            feature_vector(bad)


def test_deterministic_and_input_untouched() -> None:
    image = np.random.default_rng(3).integers(0, 256, (120, 90, 3), dtype=np.uint8)
    copy = image.copy()
    view = image.view()
    view.flags.writeable = False
    a = feature_vector(view, ALL)
    b = feature_vector(image, ALL)
    assert a.tobytes() == b.tobytes()
    assert np.array_equal(image, copy)


def test_flat_image_known_values() -> None:
    grey = np.full((50, 70, 3), 128, np.uint8)
    f = extract_features(grey, ALL)
    assert f["feat.texture.lbp_8"] == 1.0  # every neighbour equal: the "all ones" code
    assert f["feat.edges.grad_mean"] == 0.0
    assert f["feat.edges.edge_density"] == 0.0
    assert all(f[f"feat.edges.orient_hist_{i}"] == 0.0 for i in range(8))
    assert f["feat.color.chromatic_share"] == 0.0
    assert f["feat.color.l_std"] == 0.0
    assert abs(f["feat.color.a_mean"]) < 1e-3
    assert abs(f["feat.color.b_mean"]) < 1e-3
    assert f["feat.color.l_hist_4"] == 1.0  # L* 53.6 in bin [50, 62.5)
    assert f["feat.size.log2_width"] == pytest.approx(np.log2(70), abs=1e-6)
    assert f["feat.size.log2_aspect"] == pytest.approx(np.log2(70 / 50), abs=1e-6)
    white = extract_features(np.full((10, 10, 3), 255, np.uint8), ["color"])
    assert white["feat.color.l_mean"] == 1.0
    assert white["feat.color.l_hist_7"] == 1.0


def test_histograms_are_shares() -> None:
    image = np.random.default_rng(5).integers(0, 256, (90, 130, 3), dtype=np.uint8)
    f = extract_features(image, ALL)
    lhist = sum(f[f"feat.color.l_hist_{i}"] for i in range(8))
    hue = sum(f[f"feat.color.hue_hist_{i}"] for i in range(8))
    assert lhist == pytest.approx(1.0, abs=1e-5)
    assert hue == pytest.approx(f["feat.color.chromatic_share"], abs=1e-5)
    assert sum(f[f"feat.texture.lbp_{i}"] for i in range(10)) == pytest.approx(1.0, abs=1e-5)
    orient = sum(f[f"feat.edges.orient_hist_{i}"] for i in range(8))
    assert orient == pytest.approx(1.0, abs=1e-5)
    hog = [f[f"feat.hog.hog_{i:03d}"] for i in range(144)]
    assert min(hog) >= 0.0
    assert max(hog) <= 1.0


def test_colour_and_orientation_respond_to_content() -> None:
    red = np.zeros((40, 40, 3), np.uint8)
    red[..., 2] = 255
    f = extract_features(red, ["color"])
    assert f["feat.color.chromatic_share"] == 1.0
    assert f["feat.color.a_mean"] > 0.5  # red: strongly positive a*
    assert f["feat.color.hue_hist_0"] == 1.0  # hue about 40 degrees: first 45-degree bin
    h = extract_features(stripes("h"), ["edges", "hog"])
    v = extract_features(stripes("v"), ["edges", "hog"])
    # horizontal stripes have vertical gradients (90 degrees: bin 4), vertical ones bin 0
    assert h["feat.edges.orient_hist_4"] > 0.9
    assert v["feat.edges.orient_hist_0"] > 0.9
    hv = np.array([h[k] for k in h if ".hog." in k])
    vv = np.array([v[k] for k in v if ".hog." in k])
    assert float(np.abs(hv - vv).sum()) > 5.0


def test_values_comparable_across_sizes() -> None:
    small = stripes("v", (256, 160), period=8)  # longer side 256: the working size
    large = np.repeat(np.repeat(small, 4, axis=0), 4, axis=1)  # same picture, 4x larger
    a = extract_features(small, ["color", "edges"])
    b = extract_features(large, ["color", "edges"])
    for key in ("feat.color.l_mean", "feat.color.a_mean", "feat.color.chromatic_share"):
        assert a[key] == pytest.approx(b[key], abs=0.02)
    assert b["feat.edges.orient_hist_0"] > 0.9
