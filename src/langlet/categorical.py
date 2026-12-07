"""Uniform, balanced categorical-Haar root-to-leaf coefficient paths.

A categorical symbol is a leaf index in [0, M). Its exact-numerical Haar path
consists of one positive scaling coefficient and one signed coefficient at
each visited internal node. The sign gives a self-delimiting branch decision.
The path is not presented as a compressed bitstream.
"""

from __future__ import annotations
import math
from typing import List, Sequence, Tuple
from .errors import StreamError


def path_for(index: int, alphabet_size: int) -> List[float]:
    if not isinstance(alphabet_size, int) or alphabet_size <= 0:
        raise ValueError("alphabet_size must be positive")
    if not isinstance(index, int) or not (0 <= index < alphabet_size):
        raise ValueError("categorical index is outside the alphabet")
    m = alphabet_size
    scale = 1.0 / math.sqrt(m)
    path = [scale]
    lo, hi = 0, m
    while hi - lo > 1:
        mid = (lo + hi) // 2
        nl, nr, nn = mid - lo, hi - mid, hi - lo
        if index < mid:
            path.append(scale * math.sqrt((nr * m) / (nl * nn)))
            hi = mid
        else:
            path.append(-scale * math.sqrt((nl * m) / (nr * nn)))
            lo = mid
    return path


def read_path(values: Sequence[float], cursor: int, alphabet_size: int, *, tolerance: float = 1e-8) -> Tuple[int, int]:
    """Return (leaf index, next cursor) and check every numerical coefficient."""
    if not isinstance(alphabet_size, int) or alphabet_size <= 0:
        raise StreamError("invalid categorical alphabet size")
    if not isinstance(cursor, int) or cursor < 0:
        raise StreamError("invalid path cursor")
    m = alphabet_size
    scale = 1.0 / math.sqrt(m)
    if cursor >= len(values) or not _finite_near(values[cursor], scale, tolerance):
        raise StreamError("missing or invalid categorical scaling coefficient")
    cursor += 1
    lo, hi = 0, m
    while hi - lo > 1:
        if cursor >= len(values):
            raise StreamError("truncated categorical path")
        x = values[cursor]
        mid = (lo + hi) // 2
        nl, nr, nn = mid - lo, hi - mid, hi - lo
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) or x == 0:
            raise StreamError("invalid categorical branch coefficient")
        if x > 0:
            expected = scale * math.sqrt((nr * m) / (nl * nn))
            hi = mid
        else:
            expected = -scale * math.sqrt((nl * m) / (nr * nn))
            lo = mid
        if not _finite_near(x, expected, tolerance):
            raise StreamError("categorical coefficient does not match selected branch")
        cursor += 1
    return lo, cursor


def _finite_near(x: object, y: float, tolerance: float) -> bool:
    return (not isinstance(x, bool) and isinstance(x, (int, float)) and
            math.isfinite(x) and abs(x - y) <= tolerance * max(1.0, abs(y)))
