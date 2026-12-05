"""Chart-free colour. Oracles: a hand sRGB encode, a hand angular error, and a typed Bradford map.

Scenes are linear reflectances times a known light, then IEC sRGB, stored as BGR.
"""

from __future__ import annotations

import sys

import numpy as np

sys.path.insert(0, "/home/mohammed/.cache/aii-rev2")

import aiimagekit
from aiimagekit.analyze import AnalysisConfig, WhiteBalanceSettings, analyze
from aiimagekit.color.illuminant import estimate_all, estimate_illuminant
from aiimagekit.color.white_balance import Adaptation, correction_matrix, white_balance
from aiimagekit.context.schema import JSON_SCHEMA, SCHEMA_VERSION, validate_context

# IEC 61966-2-1, four decimals, typed here rather than imported.
RGB_TO_XYZ = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)
XYZ_TO_RGB = np.linalg.inv(RGB_TO_XYZ)
BRADFORD = np.array(
    [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
)
# CIE illuminant A, 2 degree, Y = 1.
ILLUM_A = np.array([1.09850, 1.0, 0.35585])


def show(key: str, *parts: object) -> None:
    print(key, *parts, flush=True)


def ang(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def encode(linear_rgb: np.ndarray, full: int = 255) -> np.ndarray:
    v = np.clip(linear_rgb, 0.0, 1.0)
    enc = np.where(v <= 0.0031308, v * 12.92, 1.055 * np.power(v, 1.0 / 2.4) - 0.055)
    rgb = np.round(enc * full).astype(np.uint16 if full > 255 else np.uint8)
    return np.ascontiguousarray(rgb[..., ::-1])


def grey_reflectance(n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    ref = rng.uniform(0.25, 0.75, (n, n, 3))
    return ref * (0.45 / ref.mean(axis=(0, 1)))


def main() -> None:
    show("FILE", aiimagekit.__file__)
    show("SCHEMA", SCHEMA_VERSION)
    lights = [
        np.array([1.0, 0.72, 0.48]),
        np.array([0.55, 0.8, 1.0]),
        np.array([1.0, 1.0, 1.0]),
        np.array([0.9, 0.62, 0.4]),
    ]
    for i, light in enumerate(lights):
        scene = encode(grey_reflectance(72, i) * light)
        est = estimate_all(scene)
        bits = []
        for method, item in est.items():
            err = None if item.illuminant is None else round(ang(item.illuminant, light), 3)
            bits.append(f"{method.value}:{item.verdict.value}:{err}")
        show(f"GREY{i}", " ".join(bits))

    # White patch under the first light: a bright neutral occupies the top percentile.
    light = lights[0]
    ref = grey_reflectance(80, 9) * 0.5
    ref[8:36, 8:36] = 0.95
    scene = encode(ref * light)
    for name in ("white_patch", "shades_of_grey", "grey_edge", "grey_world"):
        item = estimate_illuminant(scene, name)
        err = None if item.illuminant is None else round(ang(item.illuminant, light), 3)
        show(name.upper(), item.verdict.value, item.reliable, err, item.warnings[:1])

    # Single colour, clipping, and a green-dominated scene.
    one = encode(np.broadcast_to(np.array([0.45, 0.22, 0.12]), (64, 64, 3)))
    item = estimate_illuminant(one, "grey_world")
    show("SINGLE", item.verdict.value, item.reliable, [m.name for m in item.measurements if m.verdict.value == "fail"])
    wb = white_balance(one, method="grey_world")
    show("SINGLE_WB", wb.applied if hasattr(wb, "applied") else wb.image is not None, wb.accuracy[:24], wb.warnings[:1])
    forced = white_balance(one, method="grey_world", force=True)
    show("FORCED", forced.image is not None, "absolute" in forced.accuracy)

    hot = encode(grey_reflectance(64, 4) * np.array([1.0, 0.8, 0.6]))
    hot[:20] = 255
    item = estimate_illuminant(hot, "grey_world")
    show("CLIPPED", item.verdict.value, [round(m.value, 3) if m.value is not None else None for m in item.measurements])

    green = np.broadcast_to(np.array([0.22, 0.62, 0.18]), (80, 80, 3)).copy()
    green[6:28, 6:28] = 0.92
    scene = encode(green)
    est = estimate_all(scene)
    show(
        "GREEN",
        {m.value: (e.verdict.value, None if e.illuminant is None else round(ang(e.illuminant, np.ones(3)), 2)) for m, e in est.items()},
    )
    ctx = analyze(scene, AnalysisConfig(white_balance=WhiteBalanceSettings(apply_to_regions=True)))
    data = ctx.to_dict()
    show("ANALYZE", data["schema_version"], data["color"]["accuracy"], data["color"]["white_balance"]["applied"], data["color"]["white_balance"].get("method_spread_deg"))
    show("ANALYZE_VALID", validate_context(data))
    bare = dict(data)
    bare["color"] = dict(data["color"])
    bare["color"].pop("accuracy")
    show("WITHOUT_ACCURACY", validate_context(bare))
    plain = analyze(scene)
    show("DEFAULT_ACCURACY", plain.to_dict()["color"]["accuracy"])

    # Reference surface: the bright neutral square.
    balanced = white_balance(scene, reference_region=(6, 6, 22, 22), adaptation="von_kries")
    bradford = white_balance(scene, reference_region=(6, 6, 22, 22), adaptation="bradford")
    show("REF_VK", balanced.image is not None, None if balanced.cast_after is None else round(balanced.cast_after.chroma, 3), "absolute" in balanced.accuracy)
    show("REF_BR", None if bradford.cast_after is None else round(bradford.cast_after.chroma, 3))
    # Both adaptations send the reference white to neutral: the casts after should both be small.
    # The maps differ off the white. Compare one saturated pixel.
    if balanced.image is not None and bradford.image is not None:
        show("ADAPT_DIFFER", int(np.abs(balanced.image.astype(int) - bradford.image.astype(int)).max()))

    # Hand Bradford: map linear sRGB white `w` onto D65 at the same Y.
    w = np.array([0.9, 0.62, 0.4])
    y = float(RGB_TO_XYZ[1] @ w)
    white_d65 = RGB_TO_XYZ.sum(axis=1)
    lms_src = BRADFORD @ (RGB_TO_XYZ @ w)
    lms_dst = BRADFORD @ (white_d65 * y)
    cat = np.linalg.inv(BRADFORD) @ np.diag(lms_dst / lms_src) @ BRADFORD
    hand = XYZ_TO_RGB @ cat @ RGB_TO_XYZ
    lib = correction_matrix(w, Adaptation.BRADFORD)
    show("BRADFORD_GAP", round(float(np.max(np.abs(hand - lib))), 8))
    vk = np.diag(y / w)
    show("VONKRIES_GAP", round(float(np.max(np.abs(vk - correction_matrix(w, Adaptation.VON_KRIES)))), 8))

    # Non-diagonal light: Bradford-adapt a grey-mean scene from D65 to A, then estimate.
    ref = grey_reflectance(72, 5)
    src_xyz = np.einsum("ij,hwj->hwi", RGB_TO_XYZ, ref)
    # Adapt each pixel's XYZ from D65 to A.
    lms_d = BRADFORD @ white_d65
    lms_a = BRADFORD @ ILLUM_A
    adapt = np.linalg.inv(BRADFORD) @ np.diag(lms_a / lms_d) @ BRADFORD
    adapted = np.einsum("ij,hwj->hwi", XYZ_TO_RGB @ adapt, src_xyz)
    adapted = adapted / adapted.max() * 0.85
    truth = XYZ_TO_RGB @ adapt @ white_d65
    scene = encode(adapted)
    item = estimate_illuminant(scene, "grey_world")
    show("BRADFORD_SCENE", item.verdict.value, None if item.illuminant is None else round(ang(item.illuminant, truth), 3))

    # Edges.
    u16 = encode(grey_reflectance(48, 1) * lights[0], full=65535)
    item = estimate_illuminant(u16, "grey_world")
    show("U16", u16.dtype, item.verdict.value, None if item.illuminant is None else round(ang(item.illuminant, lights[0]), 3), bool(np.all(np.isfinite(item.illuminant))))
    try:
        estimate_illuminant(np.zeros((4, 4, 3), np.uint8), "grey_world")
        show("TINY", "loaded")
    except Exception as exc:
        show("TINY", type(exc).__name__)
    rgba = np.zeros((32, 32, 4), np.uint8)
    rgba[..., :3] = 128
    rgba[..., 3] = 0
    try:
        estimate_illuminant(rgba, "grey_world")
        show("ALPHA", "loaded")
    except Exception as exc:
        show("ALPHA", type(exc).__name__)
    try:
        white_balance(scene, reference_region=(200, 200, 10, 10))
        show("OUTSIDE", "returned")
    except Exception as exc:
        show("OUTSIDE", type(exc).__name__, str(exc)[:120])
    show("SCHEMA_ACCURACY_REQUIRED", "accuracy" in JSON_SCHEMA["properties"]["color"]["required"])
    show("DONE", "chartfree")


if __name__ == "__main__":
    main()
