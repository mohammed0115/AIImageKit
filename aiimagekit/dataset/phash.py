"""Perceptual hash (DCT, 64 bits) and near-duplicate clustering by Hamming distance.

Scientific basis: the DCT perceptual hash keeps the signs of the lowest spatial frequencies
of a small grey thumbnail relative to their median (Zauner, "Implementation and
Benchmarking of Perceptual Image Hash Functions", master's thesis, Upper Austria University
of Applied Sciences, 2010). Low frequencies survive resizing, re-compression and global
brightness/contrast changes; mirroring, rotation and large crops change them.

Engineering (this module, D-054/D-055):

- grey (OpenCV BT.601) -> 32 x 32 by area averaging (float32) -> orthonormal 2-D DCT-II as
  two float64 matrix products -> the 8 x 8 lowest frequencies -> bit set when the
  coefficient is above the median of the 63 AC coefficients (DC excluded). Bit ``8*row +
  col`` of the integer. Deterministic for the same OpenCV build (the resize).
- A thumbnail whose standard deviation is below ``LOW_DETAIL_STD`` grey levels has no
  structure to hash: its bits are rounding noise, so it is marked ``low_detail`` and never
  joined to other images by the hash (only identical bytes join it).
- Clustering: every pair at Hamming distance <= ``threshold`` is linked and clusters are the
  connected components (single linkage, so a chain A~B~C joins A and C even when A and C
  are further apart). Candidate pairs come from multi-index hashing: the 64 bits are cut into
  ``threshold + 1`` blocks; two hashes within ``threshold`` agree exactly on at least one
  block (pigeonhole), so only hashes sharing a block value are compared. With uniformly
  spread hashes that is about ``(t + 1) * N**2 / 2**(64 / (t + 1) + 1)`` comparisons instead
  of ``N**2 / 2``; similar images share blocks and cost more. For ``threshold`` above
  ``MULTI_INDEX_MAX_THRESHOLD`` blocks get too short to help and every pair is compared.
  Comparisons are vectorised (XOR + ``numpy.bitwise_count``) and capped: past
  ``max_pair_checks`` the search stops and says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import numpy.typing as npt

from ..core.exceptions import InvalidImageError
from ..core.types import to_gray

HASH_BITS = 64
_SIDE = 32
_LOW = 8
#: Thumbnail standard deviation (grey levels) under which an image is ``low_detail``.
LOW_DETAIL_STD = 2.0
#: Above this threshold every pair is compared (blocks of fewer than ~4 bits do not help).
MULTI_INDEX_MAX_THRESHOLD = 14
_ROW_CHUNK = 1024


def _dct_matrix(n: int) -> npt.NDArray[np.float64]:
    k = np.arange(n, dtype=np.float64)[:, None]
    i = np.arange(n, dtype=np.float64)[None, :]
    m: npt.NDArray[np.float64] = np.cos(np.pi * (2.0 * i + 1.0) * k / (2.0 * n)) * np.sqrt(2.0 / n)
    m[0] /= np.sqrt(2.0)
    return m


_DCT = _dct_matrix(_SIDE)
_WEIGHTS = np.left_shift(np.uint64(1), np.arange(HASH_BITS, dtype=np.uint64))


@dataclass(frozen=True)
class PerceptualHash:
    """A 64-bit DCT hash; ``low_detail`` means the bits carry no structure (not compared)."""

    value: int
    low_detail: bool

    @property
    def hex(self) -> str:
        return f"{self.value:016x}"


def perceptual_hash(image: npt.NDArray[np.uint8]) -> PerceptualHash:
    """DCT perceptual hash of a uint8 BGR or grey image (any size >= 1 x 1)."""
    arr = np.asarray(image)
    if arr.dtype != np.uint8 or arr.size == 0:
        raise InvalidImageError(f"expected a non-empty uint8 image, got {arr.dtype} {arr.shape}")
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = to_gray(np.ascontiguousarray(arr))
    elif arr.ndim != 2:
        raise InvalidImageError(f"expected H x W or H x W x 3 image, got shape {arr.shape}")
    gray = arr.astype(np.float32)
    thumb = cv2.resize(gray, (_SIDE, _SIDE), interpolation=cv2.INTER_AREA).astype(np.float64)
    coeffs = _DCT @ thumb @ _DCT.T
    low = coeffs[:_LOW, :_LOW].ravel()
    bits = low > np.median(low[1:])
    value = int(np.sum(_WEIGHTS[bits], dtype=np.uint64))
    return PerceptualHash(value=value, low_detail=bool(float(np.std(thumb)) < LOW_DETAIL_STD))


def hamming(a: int, b: int) -> int:
    """Number of differing bits between two hashes."""
    return (a ^ b).bit_count()


@dataclass(frozen=True)
class LinkResult:
    """Connected components of the "within threshold" graph over the input hashes.

    ``component[i]`` is the smallest input index of the component holding ``i``.
    """

    component: tuple[int, ...]
    pair_checks: int
    complete: bool
    method: str


def _blocks(threshold: int) -> list[tuple[int, int]]:
    """``threshold + 1`` contiguous (offset, width) bit ranges covering 64 bits."""
    m = threshold + 1
    base, extra = divmod(HASH_BITS, m)
    out, off = [], 0
    for b in range(m):
        width = base + (1 if b < extra else 0)
        out.append((off, width))
        off += width
    return out


def link_near(hashes: npt.NDArray[np.uint64], threshold: int, max_pair_checks: int) -> LinkResult:
    """Cluster ``hashes`` (distinct values work best) by Hamming distance <= ``threshold``.

    The order of work is fixed (blocks in bit order, runs in block-value order, rows in input
    order), so a capped search stops at the same place every time.
    """
    n = int(hashes.shape[0])
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def result(checks: int, complete: bool, method: str) -> LinkResult:
        return LinkResult(tuple(find(i) for i in range(n)), checks, complete, method)

    if threshold <= MULTI_INDEX_MAX_THRESHOLD:
        method = f"multi_index_{threshold + 1}_blocks"
        keyings = [
            (hashes >> np.uint64(off)) & np.uint64((1 << width) - 1)
            for off, width in _blocks(threshold)
        ]
    else:
        method = "all_pairs"
        keyings = [np.zeros(n, dtype=np.uint64)]
    checks = 0
    for keys in keyings:
        order = np.argsort(keys, kind="stable")
        sorted_keys = keys[order]
        cuts = np.flatnonzero(np.diff(sorted_keys)) + 1
        starts = np.concatenate(([0], cuts)).tolist()
        ends = np.concatenate((cuts, [n])).tolist()
        for start, end in zip(starts, ends, strict=True):
            size = end - start
            if size < 2:
                continue
            cost = size * (size - 1) // 2
            if checks + cost > max_pair_checks:
                return result(checks, False, method)
            checks += cost
            members = np.sort(order[start:end])
            values = hashes[members]
            for r0 in range(0, size, _ROW_CHUNK):
                rows = values[r0 : r0 + _ROW_CHUNK]
                dist = np.bitwise_count(rows[:, None] ^ values[None, r0:])
                close_r, close_c = np.nonzero(np.triu(dist <= threshold, k=1))
                for r, c in zip(close_r.tolist(), close_c.tolist(), strict=True):
                    a, b = find(int(members[r0 + r])), find(int(members[r0 + c]))
                    if a != b:
                        # The smaller index becomes the root: roots are component minima.
                        parent[max(a, b)] = min(a, b)
    return result(checks, True, method)
