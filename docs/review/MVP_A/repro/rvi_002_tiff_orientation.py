"""RVI-002. A TIFF orientation tag is not recorded.

The file stores an unrotated raster plus tag 274 = 6. Pillow applies that tag while
decoding and then drops it. load_image reads the tag after decode, so it reports
orientation 1. A JPEG with the same tag is recorded as 6 and marked applied.
"""

from __future__ import annotations

import io
import struct
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "/home/mohammed/AIImageKit-review")

from aiimagekit.io.loader import load_image

base = np.zeros((32, 40, 3), np.uint8)
base[:16, :20] = (255, 0, 0)
base[:16, 20:] = (0, 255, 0)
base[16:, :20] = (0, 0, 255)
base[16:, 20:] = (255, 255, 255)
upright = np.rot90(base, 3)

plain = io.BytesIO()
Image.fromarray(base, "RGB").save(plain, format="TIFF")
data = bytearray(plain.getvalue())
ifd = struct.unpack_from("<I", data, 4)[0]
count = struct.unpack_from("<H", data, ifd)[0]
entries = [data[ifd + 2 + 12 * i : ifd + 2 + 12 * (i + 1)] for i in range(count)]
entries.append(struct.pack("<HHII", 274, 3, 1, 6))
entries.sort(key=lambda entry: struct.unpack_from("<H", entry)[0])
new_ifd = len(data)
tiff = data + struct.pack("<H", len(entries)) + b"".join(entries) + struct.pack("<I", 0)
struct.pack_into("<I", tiff, 4, new_ifd)

loaded = load_image(bytes(tiff))
print(
    "TIFF",
    "recorded",
    loaded.exif_orientation,
    "applied",
    loaded.orientation_applied,
    "original_size",
    loaded.original_size,
    "pixels_upright",
    bool(np.array_equal(loaded.rgb, upright)),
    "pixels_stored",
    bool(np.array_equal(loaded.rgb, base)),
)

jpeg = io.BytesIO()
exif = Image.Exif()
exif[274] = 6
Image.fromarray(base, "RGB").save(jpeg, format="JPEG", exif=exif.tobytes(), quality=95)
jpeg_loaded = load_image(jpeg.getvalue())
print(
    "JPEG",
    "recorded",
    jpeg_loaded.exif_orientation,
    "applied",
    jpeg_loaded.orientation_applied,
    "original_size",
    jpeg_loaded.original_size,
    "size",
    jpeg_loaded.size,
)
