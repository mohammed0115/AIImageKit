"""Builds a minimal ICC v2 matrix/TRC RGB profile in bytes (test oracle helper, no files).

The profile has the sRGB primaries (D50-adapted, as ICC requires) but a *linear* tone curve
(gamma 1.0). A pixel value v stored under it is linear light v/255, so after conversion to
sRGB it must equal 255 * srgb_encode(v / 255): an analytic expectation.
"""

from __future__ import annotations

import struct

# sRGB colorants adapted to D50 (Bradford), from the sRGB/ICC specification.
_RXYZ = (0.4360747, 0.2225045, 0.0139322)
_GXYZ = (0.3850649, 0.7168786, 0.0971045)
_BXYZ = (0.1430804, 0.0606169, 0.7141733)
_D50 = (0.9642, 1.0, 0.8249)


def _s15(v: float) -> bytes:
    return struct.pack(">i", round(v * 65536))


def _xyz_tag(xyz: tuple[float, float, float]) -> bytes:
    return b"XYZ " + b"\0" * 4 + b"".join(_s15(c) for c in xyz)


def _curv_gamma(gamma: float) -> bytes:
    return b"curv" + b"\0" * 4 + struct.pack(">I", 1) + struct.pack(">H", round(gamma * 256))


def _desc(text: str) -> bytes:
    raw = text.encode("ascii") + b"\0"
    body = b"desc" + b"\0" * 4 + struct.pack(">I", len(raw)) + raw
    body += struct.pack(">II", 0, 0) + struct.pack(">HB", 0, 0) + b"\0" * 67
    return body


def _text(text: str) -> bytes:
    return b"text" + b"\0" * 4 + text.encode("ascii") + b"\0"


def linear_srgb_profile(description: str = "Linear sRGB test") -> bytes:
    trc = _curv_gamma(1.0)
    tags = [
        (b"desc", _desc(description)),
        (b"cprt", _text("none")),
        (b"wtpt", _xyz_tag(_D50)),
        (b"rXYZ", _xyz_tag(_RXYZ)),
        (b"gXYZ", _xyz_tag(_GXYZ)),
        (b"bXYZ", _xyz_tag(_BXYZ)),
        (b"rTRC", trc),
        (b"gTRC", trc),
        (b"bTRC", trc),
    ]
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table = struct.pack(">I", n)
    data = b""
    for sig, body in tags:
        while len(body) % 4:
            body += b"\0"
        table += sig + struct.pack(">II", offset + len(data), len(body))
        data += body
    size = 128 + len(table) + len(data)
    header = bytearray(128)
    header[0:4] = struct.pack(">I", size)
    header[8:12] = bytes([2, 0x10, 0, 0])  # version 2.1
    header[12:16] = b"mntr"
    header[16:20] = b"RGB "
    header[20:24] = b"XYZ "
    header[36:40] = b"acsp"
    header[64:68] = struct.pack(">I", 0)  # perceptual
    header[68:80] = b"".join(_s15(c) for c in _D50)
    return bytes(header) + table + data
