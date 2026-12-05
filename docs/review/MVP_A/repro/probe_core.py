"""Independent probes for AIImageKit MVP-A. Oracles are numpy / the CIE formulas / hand-built files.

Does not import the repository tests. Prints one line per observation.
"""

from __future__ import annotations

import ast
import io
import json
import struct
import subprocess
import sys
import tempfile
import traceback
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

REPO = Path("/home/mohammed/AIImageKit-review")
sys.path.insert(0, str(REPO))

import aiimagekit as aik  # noqa: E402
from aiimagekit.color.chart import ColorChart, calibrate_from_image  # noqa: E402
from aiimagekit.color.convert import bgr_u8_to_lab  # noqa: E402
from aiimagekit.color.delta_e import delta_e_2000  # noqa: E402
from aiimagekit.color.measure import check_white_reference  # noqa: E402
from aiimagekit.context.schema import JSON_SCHEMA, validate_context  # noqa: E402
from aiimagekit.core.exceptions import (  # noqa: E402
    AIImageKitError,
    DetectionError,
    ImageLoadError,
    ImageTooLargeError,
    InvalidImageError,
    UnsupportedFormatError,
)
from aiimagekit.core.limits import LoadLimits  # noqa: E402
from aiimagekit.io.loader import load_image  # noqa: E402
from aiimagekit.quality.blur import assess_blur, reblur_score  # noqa: E402
from aiimagekit.quality.exposure import ExposureThresholds, assess_exposure  # noqa: E402
from aiimagekit.quality.glare import assess_glare  # noqa: E402
from aiimagekit.quality.noise import assess_noise  # noqa: E402

import cv2  # noqa: E402


def show(key: str, value: object) -> None:
    print(f"{key} {value}", flush=True)


def exc_name(fn) -> str:
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__ + ("" if isinstance(exc, AIImageKitError) else " NOT_LIBRARY")
    return "NO_EXCEPTION"


# --- independent colour (IEC 61966-2-1 / CIE 15), not the library -----------------------

_M = np.array(
    [[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]
)
_MINV = np.linalg.inv(_M)
_W = _M.sum(axis=1)
_EPS = (6.0 / 29.0) ** 3
_KINV = 1.0 / (3.0 * (6.0 / 29.0) ** 2)


def _enc(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def _dec(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def oracle_lab_from_rgb_u8(rgb: np.ndarray) -> np.ndarray:
    lin = _dec(np.asarray(rgb, np.float64) / 255.0)
    xyz = lin @ _M.T
    t = xyz / _W
    f = np.where(t > _EPS, np.cbrt(t), t * _KINV + 4.0 / 29.0)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def oracle_rgb_u8_from_lab(lab: np.ndarray) -> np.ndarray:
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    t = np.where(f > 6 / 29, f**3, (f - 4 / 29) / _KINV)
    rgb = _enc((t * _W) @ _MINV.T)
    return np.round(rgb * 255).astype(np.uint8)


def oracle_de2000(lab1: np.ndarray, lab2: np.ndarray) -> float:
    l1, a1, b1 = [float(v) for v in lab1]
    l2, a2, b2 = [float(v) for v in lab2]
    c1 = np.hypot(a1, b1)
    c2 = np.hypot(a2, b2)
    cm = ((c1 + c2) / 2) ** 7
    g = 0.5 * (1 - np.sqrt(cm / (cm + 25**7)))
    ap1, ap2 = a1 * (1 + g), a2 * (1 + g)
    cp1, cp2 = np.hypot(ap1, b1), np.hypot(ap2, b2)
    hp1 = 0 if cp1 == 0 else np.degrees(np.arctan2(b1, ap1)) % 360
    hp2 = 0 if cp2 == 0 else np.degrees(np.arctan2(b2, ap2)) % 360
    dlp, dcp = l2 - l1, cp2 - cp1
    dh = 0.0 if cp1 * cp2 == 0 else hp2 - hp1
    if dh > 180:
        dh -= 360
    elif dh < -180:
        dh += 360
    dhp = 2 * np.sqrt(cp1 * cp2) * np.sin(np.radians(dh) / 2)
    lp = (l1 + l2) / 2
    cp = (cp1 + cp2) / 2
    if cp1 * cp2 == 0:
        hp = hp1 + hp2
    elif abs(hp1 - hp2) > 180:
        hp = (hp1 + hp2 + 360) / 2 if hp1 + hp2 < 360 else (hp1 + hp2 - 360) / 2
    else:
        hp = (hp1 + hp2) / 2
    t = (
        1
        - 0.17 * np.cos(np.radians(hp - 30))
        + 0.24 * np.cos(np.radians(2 * hp))
        + 0.32 * np.cos(np.radians(3 * hp + 6))
        - 0.20 * np.cos(np.radians(4 * hp - 63))
    )
    dth = 30 * np.exp(-(((hp - 275) / 25) ** 2))
    rc = 2 * np.sqrt(cp**7 / (cp**7 + 25**7))
    sl = 1 + 0.015 * (lp - 50) ** 2 / np.sqrt(20 + (lp - 50) ** 2)
    sc = 1 + 0.045 * cp
    sh = 1 + 0.015 * cp * t
    rt = -np.sin(np.radians(2 * dth)) * rc
    return float(np.sqrt((dlp / sl) ** 2 + (dcp / sc) ** 2 + (dhp / sh) ** 2 + rt * (dcp / sc) * (dhp / sh)))


# Sharma, Wu, Dalal 2005, the 34 published pairs (both orders checked separately).
SHARMA = [
    (50, 2.6772, -79.7751, 50, 0, -82.7485, 2.0425),
    (50, 3.1571, -77.2803, 50, 0, -82.7485, 2.8615),
    (50, 2.8361, -74.0200, 50, 0, -82.7485, 3.4412),
    (50, -1.3802, -84.2814, 50, 0, -82.7485, 1.0000),
    (50, -1.1848, -84.8006, 50, 0, -82.7485, 1.0000),
    (50, -0.9009, -85.5211, 50, 0, -82.7485, 1.0000),
    (50, 0, 0, 50, -1, 2, 2.3669),
    (50, -1, 2, 50, 0, 0, 2.3669),
    (50, 2.4900, -0.0010, 50, -2.4900, 0.0009, 7.1792),
    (50, 2.4900, -0.0010, 50, -2.4900, 0.0010, 7.1792),
    (50, 2.4900, -0.0010, 50, -2.4900, 0.0011, 7.2195),
    (50, 2.4900, -0.0010, 50, -2.4900, 0.0012, 7.2195),
    (50, -0.0010, 2.4900, 50, 0.0009, -2.4900, 4.8045),
    (50, -0.0010, 2.4900, 50, 0.0010, -2.4900, 4.8045),
    (50, -0.0010, 2.4900, 50, 0.0011, -2.4900, 4.7461),
    (50, 2.5, 0, 50, 0, -2.5, 4.3065),
    (50, 2.5, 0, 73, 25, -18, 27.1492),
    (50, 2.5, 0, 61, -5, 29, 22.8977),
    (50, 2.5, 0, 56, -27, -3, 31.9030),
    (50, 2.5, 0, 58, 24, 15, 19.4535),
    (50, 2.5, 0, 50, 3.1736, 0.5854, 1.0000),
    (50, 2.5, 0, 50, 3.2972, 0.0000, 1.0000),
    (50, 2.5, 0, 50, 1.8634, 0.5757, 1.0000),
    (50, 2.5, 0, 50, 3.2592, 0.3350, 1.0000),
    (60.2574, -34.0099, 36.2677, 60.4626, -34.1751, 39.4387, 1.2644),
    (63.0109, -31.0961, -5.8663, 62.8187, -29.7946, -4.0864, 1.2630),
    (61.2901, 3.7196, -5.3901, 61.4292, 2.2480, -4.9620, 1.8731),
    (35.0831, -44.1164, 3.7933, 35.0232, -40.0716, 1.5901, 1.8649),
    (22.7233, 20.0904, -46.6940, 23.0331, 14.9730, -42.5619, 2.0373),
    (36.4612, 47.8580, 18.3852, 36.2715, 50.5065, 21.2231, 1.4146),
    (90.8027, -2.0831, 1.4410, 91.1528, -1.6435, 0.0447, 1.4441),
    (90.9257, -0.5406, -0.9208, 88.6381, -0.8985, -0.7239, 1.5381),
    (6.7747, -0.2908, -2.4247, 5.8714, -0.0985, -2.2286, 0.6377),
    (2.0776, 0.0795, -1.1350, 0.9033, -0.0636, -0.5514, 0.9082),
]


def png_chunk(tag: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)


def png_header(w: int, h: int) -> bytes:
    """IHDR plus a tiny IDAT so Pillow will read the declared size, and no pixel buffer."""
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00" * 8)
    return (
        b"\x89PNG\r\n\x1a\n"
        + png_chunk(b"IHDR", ihdr)
        + png_chunk(b"IDAT", idat)
        + png_chunk(b"IEND", b"")
    )


def save(im: Image.Image, fmt: str, **kw) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format=fmt, **kw)
    return buf.getvalue()


def orient_expected(rgb: np.ndarray, ori: int) -> np.ndarray:
    if ori == 1:
        return rgb
    if ori == 2:
        return rgb[:, ::-1]
    if ori == 3:
        return rgb[::-1, ::-1]
    if ori == 4:
        return rgb[::-1]
    if ori == 5:
        return np.transpose(rgb, (1, 0, 2))
    if ori == 6:
        return np.rot90(rgb, 3)
    if ori == 7:
        return np.rot90(np.transpose(rgb, (1, 0, 2)), 2)
    if ori == 8:
        return np.rot90(rgb, 1)
    raise ValueError(ori)


def linear_profile() -> bytes:
    def s15(v: float) -> bytes:
        return struct.pack(">i", round(v * 65536))

    def xyz(vals: tuple[float, float, float]) -> bytes:
        return b"XYZ " + b"\0" * 4 + b"".join(s15(c) for c in vals)

    trc = b"curv" + b"\0" * 4 + struct.pack(">IH", 1, 256)
    desc_txt = b"linear-test\0"
    desc = b"desc" + b"\0" * 4 + struct.pack(">I", len(desc_txt)) + desc_txt
    desc += struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67
    tags = [
        (b"desc", desc),
        (b"cprt", b"text" + b"\0" * 4 + b"none\0"),
        (b"wtpt", xyz((0.9642, 1.0, 0.8249))),
        (b"rXYZ", xyz((0.4360747, 0.2225045, 0.0139322))),
        (b"gXYZ", xyz((0.3850649, 0.7168786, 0.0971045))),
        (b"bXYZ", xyz((0.1430804, 0.0606169, 0.7141733))),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
    ]
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table = struct.pack(">I", n)
    data = b""
    for sig, body in tags:
        body += b"\0" * ((4 - len(body) % 4) % 4)
        table += sig + struct.pack(">II", offset + len(data), len(body))
        data += body
    size = 128 + len(table) + len(data)
    header = bytearray(128)
    header[0:4] = struct.pack(">I", size)
    header[8:12] = bytes([2, 0x10, 0, 0])
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    header[36:40] = b"acsp"
    header[68:80] = b"".join(s15(c) for c in (0.9642, 1.0, 0.8249))
    return bytes(header) + table + data


def child_load(blob: bytes) -> str:
    path = Path(tempfile.mkstemp(prefix="aik-bomb-")[1])
    path.write_bytes(blob)
    code = (
        "import os,sys\n"
        f"sys.path.insert(0,{str(REPO)!r})\n"
        "from aiimagekit.io.loader import load_image\n"
        "from aiimagekit.core.exceptions import AIImageKitError\n"
        f"p={str(path)!r}\n"
        "try:\n"
        "    load_image(p)\n"
        "    print('NO_EXCEPTION')\n"
        "except AIImageKitError as e:\n"
        "    print(type(e).__name__)\n"
        "except BaseException as e:\n"
        "    print(type(e).__name__+' NOT_LIBRARY')\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except subprocess.TimeoutExpired:
        path.unlink(missing_ok=True)
        return "TIMEOUT"
    path.unlink(missing_ok=True)
    line = (proc.stdout or "").strip().splitlines()
    if proc.returncode < 0:
        return f"SIGNAL_{ -proc.returncode}"
    if not line:
        err = (proc.stderr or "").strip().splitlines()
        return f"rc={proc.returncode} {err[-1][:180] if err else ''}"
    return line[-1]


def main() -> None:
    show("FILE", aik.__file__)
    show("CV", cv2.__version__)
    show("PIL", Image.__version__)
    show("NP", np.__version__)

    # formats and failures
    rgb = np.zeros((16, 16, 3), np.uint8)
    rgb[:, :] = (10, 20, 30)
    for fmt, kw in (
        ("PNG", {}),
        ("JPEG", {"quality": 95}),
        ("TIFF", {}),
        ("BMP", {}),
        ("WEBP", {"lossless": True}),
    ):
        loaded = load_image(save(Image.fromarray(rgb, "RGB"), fmt, **kw))
        pix = loaded.rgb[0, 0].tolist()
        show(f"FMT_{fmt}", f"{loaded.source_format} pix={pix} mode={loaded.source_mode}")

    show("GIF", exc_name(lambda: load_image(b"GIF89a" + b"\x01\x00\x01\x00" + b"\x00" * 20)))
    show("PDF", exc_name(lambda: load_image(b"%PDF-1.4\n")))
    show("HEIF", exc_name(lambda: load_image(b"\x00\x00\x00\x18ftypheic" + b"\x00" * 16)))
    show("AVIF", exc_name(lambda: load_image(b"\x00\x00\x00\x18ftypavif" + b"\x00" * 16)))
    show("EMPTY", exc_name(lambda: load_image(b"")))
    show("JUNK_JPEG", exc_name(lambda: load_image(b"\xff\xd8\xff" + b"\x00" * 40)))
    show("BMP_PREFIX", exc_name(lambda: load_image(b"BM" + b"not-a-bitmap")))
    show("MISSING", exc_name(lambda: load_image("/tmp/aik-no-such-image.png")))
    tiny = save(Image.fromarray(rgb, "RGB"), "PNG")
    show(
        "TOO_MANY_BYTES",
        exc_name(lambda: load_image(tiny, LoadLimits(max_bytes=len(tiny) - 1))),
    )
    show("DIM_LIMIT", exc_name(lambda: load_image(tiny, LoadLimits(max_width=8))))
    show("PIXEL_LIMIT", exc_name(lambda: load_image(tiny, LoadLimits(max_pixels=10))))
    show("BOMB_PNG", child_load(png_header(100_000, 100_000)))
    show("BOMB_PNG_PIXELS", child_load(png_header(8_000, 8_000)))
    # TIFF: little-endian header + one IFD claiming a huge image, no pixel strips.
    tiff = bytearray(b"II*\x00" + struct.pack("<I", 8))
    # 2 entries: width, height
    tiff += struct.pack("<H", 2)
    tiff += struct.pack("<HHII", 256, 4, 1, 100_000)  # LONG width
    tiff += struct.pack("<HHII", 257, 4, 1, 100_000)
    tiff += struct.pack("<I", 0)
    show("BOMB_TIFF", child_load(bytes(tiff)))
    webp = b"RIFF" + struct.pack("<I", 4 + 8 + 10) + b"WEBP"
    vp8x = bytes([0x10, 0, 0, 0]) + (99999).to_bytes(3, "little") + (99999).to_bytes(3, "little")
    webp += b"VP8X" + struct.pack("<I", len(vp8x)) + vp8x
    show("BOMB_WEBP", child_load(webp))
    show("GIF_HUGE_SCREEN", child_load(b"GIF89a" + struct.pack("<HH", 50000, 50000) + b"\x00" * 16))

    # wrong extension versus magic
    with tempfile.TemporaryDirectory() as td:
        wrong = Path(td) / "photo.png"
        wrong.write_bytes(save(Image.fromarray(rgb, "RGB"), "BMP"))
        loaded = load_image(wrong)
        show("EXT_MISMATCH", f"format={loaded.source_format} pix={loaded.rgb[0, 0].tolist()}")
        link = Path(td) / "link.png"
        real = Path(td) / "real.png"
        real.write_bytes(tiny)
        link.symlink_to(real)
        show("SYMLINK", load_image(link).source_format)

    # truncated real jpeg
    jpg = save(Image.fromarray(rgb, "RGB"), "JPEG", quality=90)
    show("TRUNC_JPEG", exc_name(lambda: load_image(jpg[: len(jpg) // 2])))

    # 16-bit, alpha, palette, gray, frames
    g16 = np.full((8, 8), 2570, np.uint16)
    loaded = load_image(save(Image.fromarray(g16), "PNG"))
    show("I16", f"pix={loaded.rgb[0, 0].tolist()} notes={loaded.warnings}")
    rgba = np.zeros((8, 8, 4), np.uint8)
    rgba[0, 0] = (255, 0, 0, 0)
    rgba[0, 1] = (0, 255, 0, 255)
    loaded = load_image(save(Image.fromarray(rgba, "RGBA"), "PNG"))
    show("ALPHA", f"p00={loaded.rgb[0, 0].tolist()} p01={loaded.rgb[0, 1].tolist()} notes={loaded.warnings}")
    pal = Image.new("P", (8, 8))
    pal.putpalette([0, 0, 0, 9, 8, 7] + [0] * (768 - 6))
    pal.putpixel((3, 3), 1)
    loaded = load_image(save(pal, "PNG"))
    show("PALETTE", f"mode={loaded.source_mode} pix={loaded.rgb[3, 3].tolist()}")
    gray = Image.fromarray(np.full((8, 8), 40, np.uint8), "L")
    loaded = load_image(save(gray, "PNG"))
    show("GRAY", loaded.rgb[0, 0].tolist())
    a = Image.new("RGB", (8, 8), (1, 2, 3))
    b = Image.new("RGB", (8, 8), (9, 9, 9))
    buf = io.BytesIO()
    a.save(buf, format="TIFF", save_all=True, append_images=[b])
    loaded = load_image(buf.getvalue())
    show("FRAMES", f"n={loaded.n_frames} pix={loaded.rgb[0, 0].tolist()} notes={loaded.warnings}")
    cmyk = Image.new("CMYK", (8, 8), (0, 0, 0, 0))
    loaded = load_image(save(cmyk, "TIFF"))
    show("CMYK0", f"mode={loaded.source_mode} pix={loaded.rgb[0, 0].tolist()} notes={loaded.warnings}")
    cmyk2 = Image.new("CMYK", (8, 8), (255, 0, 0, 0))
    loaded = load_image(save(cmyk2, "TIFF"))
    show("CMYK_C", f"pix={loaded.rgb[0, 0].tolist()} notes={loaded.warnings}")

    # EXIF 1..8 on a four-quadrant TIFF
    base = np.zeros((32, 40, 3), np.uint8)
    base[:16, :20] = (255, 0, 0)
    base[:16, 20:] = (0, 255, 0)
    base[16:, :20] = (0, 0, 255)
    base[16:, 20:] = (255, 255, 255)
    for ori in range(1, 9):
        im = Image.fromarray(base, "RGB")
        exif = Image.Exif()
        exif[274] = ori
        blob = save(im, "TIFF", exif=exif.tobytes())
        back = Image.open(io.BytesIO(blob))
        tag = int(back.getexif().get(274, -1))
        loaded = load_image(blob)
        exp = orient_expected(base, ori)
        ok = loaded.rgb.shape == exp.shape and np.array_equal(loaded.rgb, exp)
        show(
            f"EXIF_{ori}",
            f"tag_roundtrip={tag} applied={loaded.orientation_applied} recorded={loaded.exif_orientation} match={ok}",
        )

    # ICC: linear-light profile. Expect 255 * srgb_encode(v/255), tolerance checked numerically.
    prof = linear_profile()
    ramp = np.array([[20, 64, 128, 200, 255]], np.uint8)
    im = Image.fromarray(np.repeat(ramp, 3).reshape(1, 5, 3), "RGB")
    try:
        blob = save(im, "PNG", icc_profile=prof)
        loaded = load_image(blob)
        expect = np.round(255 * _enc(ramp.astype(np.float64) / 255.0)).astype(int)
        got = loaded.rgb[0, :, 0]
        show(
            "ICC_LINEAR",
            f"converted={loaded.converted_to_srgb} desc={loaded.icc_profile_description!r} "
            f"got={got.tolist()} expect={expect.tolist()} maxabs={int(np.max(np.abs(got.astype(int) - expect)))}",
        )
    except Exception as exc:
        show("ICC_LINEAR", f"FAIL {type(exc).__name__}: {exc}")
    im = Image.fromarray(np.full((8, 8, 3), 30, np.uint8), "RGB")
    blob = save(im, "PNG", icc_profile=b"not-a-profile")
    loaded = load_image(blob)
    show("ICC_BAD", f"converted={loaded.converted_to_srgb} pix={loaded.rgb[0, 0].tolist()} notes={loaded.warnings}")
    # sRGB profile embedded: near identity
    im = Image.fromarray(np.full((8, 8, 3), (40, 80, 120), np.uint8), "RGB")
    blob = save(im, "PNG", icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    loaded = load_image(blob)
    show(
        "ICC_SRGB",
        f"converted={loaded.converted_to_srgb} maxabs={int(np.max(np.abs(loaded.rgb.astype(int) - im)))} ",
    )

    # quality
    checker = np.indices((96, 96)).sum(axis=0) // 4 % 2
    sharp = np.stack([checker * 255] * 3, axis=-1).astype(np.uint8)
    scores = []
    for sigma in (0.0, 0.6, 1.2, 2.4, 4.8):
        img = sharp if sigma == 0 else cv2.GaussianBlur(sharp, (0, 0), sigma)
        scores.append(round(reblur_score(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)), 4))
    show("BLUR_SIGMA", scores)
    show("BLUR_MONO", all(scores[i] < scores[i + 1] for i in range(len(scores) - 1)))
    flat = np.full((64, 64), 128, np.float32)
    show("BLUR_FLAT", reblur_score(flat))
    black = np.zeros((64, 64, 3), np.uint8)
    white = np.full((64, 64, 3), 255, np.uint8)
    show("BLUR_BLACK", round(assess_blur(cv2.cvtColor(black, cv2.COLOR_BGR2GRAY)).score.value, 4))
    kern = np.zeros((15, 15), np.float32)
    kern[7, :] = 1 / 15
    motion = cv2.filter2D(sharp, -1, kern)
    rep = assess_blur(cv2.cvtColor(motion, cv2.COLOR_BGR2GRAY))
    show("MOTION", f"dir={rep.worst_direction_deg} aniso={rep.anisotropy:.4f} score={rep.score.value:.4f}")
    # exposure: 100x100, 10 black, 8 white, rest 100
    exp = np.full((100, 100, 3), 100, np.uint8)
    exp.reshape(-1, 3)[:10] = 0
    exp.reshape(-1, 3)[10:18] = 255
    er = assess_exposure(exp)
    show(
        "EXPOSURE",
        f"status={er.status.value} shadows={er.shadows.value:.4f} highlights={er.highlights.value:.4f} "
        f"mean={er.mean_luma:.4f} gray_mean={float(cv2.cvtColor(exp, cv2.COLOR_BGR2GRAY).mean()):.4f}",
    )
    show("EXPOSURE_BLACK", assess_exposure(black).status.value)
    show("EXPOSURE_WHITE", assess_exposure(white).status.value)
    # one channel blown is a highlight; a pixel with max==5 is a shadow, max==6 is not
    ch = np.full((20, 20, 3), 40, np.uint8)
    ch[0, 0] = (0, 0, 255)
    ch[0, 1] = (5, 5, 5)
    ch[0, 2] = (6, 0, 0)
    er = assess_exposure(ch, ExposureThresholds(shadow_level=5, highlight_level=250))
    show("EXPOSURE_RULE", f"shadows={er.shadows.value:.6f} highlights={er.highlights.value:.6f}")
    # glare: 30x30 white square on 100x100 dark, plus a 2x2 speck below the blob floor
    gl = np.full((100, 100, 3), 20, np.uint8)
    gl[10:40, 10:40] = 250
    gl[80:82, 80:82] = 250
    gr = assess_glare(gl)
    show("GLARE", f"fraction={gr.fraction.value:.6f} regions={gr.n_regions} area0={gr.regions[0].area_px}")
    tint = gl.copy()
    tint[10:40, 10:40] = (250, 250, 180)
    show("GLARE_TINTED", assess_glare(tint).n_regions)
    # noise on a flat field
    rng = np.random.default_rng(0)
    for sigma in (0.0, 2.0, 5.0, 10.0):
        g = np.clip(128 + rng.normal(0, sigma, (128, 128)), 0, 255).astype(np.uint8)
        est = assess_noise(g, exclude_edges=False).sigma.value
        show(f"NOISE_{sigma}", f"{est:.3f}")
    show("NOISE_TINY", exc_name(lambda: assess_noise(np.zeros((2, 2), np.uint8))))
    show("ANALYZE_1x1", exc_name(lambda: aik.analyze(np.zeros((1, 1, 3), np.uint8))))
    wide = np.full((8, 400, 3), 90, np.uint8)
    show("WIDE", exc_name(lambda: aik.analyze(wide)))

    # colour difference
    lib_err = []
    ora_err = []
    asym = []
    for row in SHARMA:
        a = np.array(row[0:3], float)
        b = np.array(row[3:6], float)
        published = row[6]
        got = float(delta_e_2000(a, b))
        lib_err.append(abs(got - published))
        ora_err.append(abs(oracle_de2000(a, b) - published))
        asym.append(abs(got - float(delta_e_2000(b, a))))
    show("DE_LIB_MAX", f"{max(lib_err):.6f}")
    show("DE_ORACLE_MAX", f"{max(ora_err):.6f}")
    show("DE_ASYM_MAX", f"{max(asym):.6f}")
    show("DE_N", len(SHARMA))
    # primaries versus this probe's IEC formulas and versus higher-precision published Lab
    published_lab = {
        "W": (100.0, 0.0, 0.0),
        "R": (53.2408, 80.0925, 67.2032),
        "G": (87.7347, -86.1827, 83.1793),
        "B": (32.2970, 79.1875, -107.8602),
    }
    swatches = {"W": (255, 255, 255), "R": (255, 0, 0), "G": (0, 255, 0), "B": (0, 0, 255)}
    for name, rgb_px in swatches.items():
        bgr = np.array(rgb_px[::-1], np.uint8)
        lib = bgr_u8_to_lab(bgr)
        ora = oracle_lab_from_rgb_u8(np.array(rgb_px, float))
        pub = np.array(published_lab[name])
        show(
            f"LAB_{name}",
            f"lib={np.round(lib, 4).tolist()} ora_abs={float(np.max(np.abs(lib - ora))):.5f} "
            f"pub_abs={float(np.max(np.abs(lib - pub))):.4f}",
        )

    # chart: known sRGB patches, a diagonal gain, identity homography
    cols_rgb = [
        (180, 40, 40),
        (40, 160, 50),
        (40, 50, 180),
        (200, 180, 40),
        (40, 170, 170),
        (170, 40, 160),
        (120, 120, 120),
        (200, 100, 50),
    ]
    labs = [tuple(oracle_lab_from_rgb_u8(np.array(c, float))) for c in cols_rgb]
    chart = ColorChart.grid("probe", labs, cols=4, patch_size=40, gap=0)
    hh, ww = 80, 160
    clean = np.zeros((hh, ww, 3), np.uint8)
    gained = np.zeros_like(clean)
    gains = np.array([1.35, 0.72, 1.05])
    for i, c in enumerate(cols_rgb):
        r, col = divmod(i, 4)
        lin = _dec(np.array(c, np.float64) / 255.0) * gains
        pix = np.round(255 * _enc(lin)).astype(np.uint8)
        clean[r * 40 : (r + 1) * 40, col * 40 : (col + 1) * 40] = c[::-1]
        gained[r * 40 : (r + 1) * 40, col * 40 : (col + 1) * 40] = pix[::-1]
    ident = np.eye(3)
    before = calibrate_from_image(gained, chart, ident, "diagonal")
    after_clean = calibrate_from_image(clean, chart, ident, "diagonal")
    show(
        "CHART_GAIN",
        f"before_mean={before.mean_after.value} before_in={float(np.nanmean(before.delta_e_before)):.4f} "
        f"after_mean={before.mean_after.value:.4f} after_max={before.max_after.value:.4f} "
        f"loo={None if before.delta_e_loo is None else round(float(np.nanmean(before.delta_e_loo)), 4)} "
        f"used={int(before.used.sum())} verdict={before.verdict.value}",
    )
    show(
        "CHART_CLEAN",
        f"after_mean={after_clean.mean_after.value:.4f} verdict={after_clean.verdict.value}",
    )
    show(
        "CHART_MISSING",
        exc_name(lambda: calibrate_from_image(gained, chart, np.array([[1, 0, 5000], [0, 1, 5000], [0, 0, 1]], float))),
    )
    partial_h = np.array([[1, 0, 130], [0, 1, 0], [0, 0, 1]], float)
    try:
        part = calibrate_from_image(gained, chart, partial_h, "matrix")
        show(
            "CHART_PARTIAL",
            f"verdict={part.verdict.value} used={int(part.used.sum())} correction={part.correction is not None} notes={part.notes}",
        )
    except DetectionError as exc:
        show("CHART_PARTIAL", f"DetectionError {exc}")

    # white reference: neutral vs cast vs ramp
    neutral = np.full((40, 40, 3), 210, np.uint8)
    wr = check_white_reference(neutral, (4, 4, 32, 32))
    show("WHITE_NEUTRAL", f"verdict={wr.verdict.value} lab={np.round(wr.lab, 3).tolist()} C={wr.chroma.value:.3f}")
    cast = neutral.copy()
    cast[:, :, 2] = 240
    cast[:, :, 0] = 180
    wr = check_white_reference(cast, (4, 4, 32, 32))
    show("WHITE_CAST", f"verdict={wr.verdict.value} C={wr.chroma.value:.3f}")

    # visual context
    with tempfile.TemporaryDirectory() as td:
        secret = Path(td) / "secret-path-token"
        secret.mkdir()
        photo = secret / "frame.png"
        photo.write_bytes(save(Image.fromarray(sharp, "RGB"), "PNG"))
        ctx = aik.analyze(photo)
        again = aik.analyze(photo)
        blob = ctx.to_json()
        show("CTX_DETERMINISTIC", blob == again.to_json())
        show("CTX_SCHEMA", f"{ctx.to_dict()['schema']} {ctx.to_dict()['schema_version']}")
        show("CTX_VALID", validate_context(ctx.to_dict()))
        show("CTX_PATH_LEAK", "secret-path-token" in blob or str(photo) in blob)
        show("CTX_BYTES", len(blob))
        show("CTX_VERDICT", ctx.verdict.value)
        # no bulky numeric pixel dump
        show("CTX_LONG_LIST", max(_len_lists(ctx.to_dict()), default=0))
    disk = json.loads((REPO / "docs/visual_context.schema.json").read_text())
    show("SCHEMA_FILE_MATCH", disk == JSON_SCHEMA)
    bad = ctx.to_dict()
    bad["verdict"] = "banana"
    show("SCHEMA_REJECTS", validate_context(bad) != [])

    # package hygiene: imports and a client-vocabulary scan of the package only
    banned_mods = {"requests", "urllib", "http", "socket", "django", "flask", "fastapi"}
    hits = []
    for path in (REPO / "aiimagekit").rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if name in banned_mods:
                    hits.append(f"{path.name}:{name}")
    show("NET_IMPORTS", hits)
    show("DONE", "core")


def _len_lists(obj: object) -> list[int]:
    out = []
    if isinstance(obj, dict):
        for v in obj.values():
            out.extend(_len_lists(v))
    elif isinstance(obj, list):
        out.append(len(obj))
        for v in obj:
            out.extend(_len_lists(v))
    return out


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)
