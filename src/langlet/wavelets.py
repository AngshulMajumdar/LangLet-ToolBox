"""Critically sampled grammar-relative Haar on three-state categorical indicators."""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Iterable, Sequence, Tuple
from .constants import FEATURE_INDEX, FEATURE_LABELS
from .errors import StreamError
from .forest import Forest

Vector = Tuple[float, float, float]


def _transposed(child: Sequence[float], perm: tuple[int, int, int]) -> list[float]:
    """T^T * child for T mapping parent-frame categories to child frame."""
    return [child[perm[i]] for i in range(3)]


def _forward(parent: Sequence[float], perm: tuple[int, int, int]) -> list[float]:
    """T * parent for T mapping parent-frame categories to child frame."""
    dest = [0.0, 0.0, 0.0]
    for i in range(3):
        dest[perm[i]] = parent[i]
    return dest


@dataclass(frozen=True)
class Coefficients:
    coarse: Tuple[Vector, ...]
    detail: Tuple[Vector, ...]

    @property
    def energy(self) -> float:
        return sum(sum(t * t for t in v) for v in self.coarse + self.detail)

    def to_dict(self) -> dict:
        return {"coarse": [list(v) for v in self.coarse],
                "detail": [list(v) for v in self.detail]}

    @classmethod
    def from_dict(cls, x: object, forest: Forest) -> "Coefficients":
        if not isinstance(x, dict) or set(x) != {"coarse", "detail"}:
            raise StreamError("Number coefficient stream must contain coarse and detail vectors")
        try:
            coarse = tuple(_vector(z) for z in x["coarse"])
            detail = tuple(_vector(z) for z in x["detail"])
        except (TypeError, ValueError, KeyError) as exc:
            raise StreamError(f"invalid Number coefficients: {exc}") from exc
        if len(coarse) != len(forest.roots) or len(detail) != len(forest.merges):
            raise StreamError("Number coefficients do not match reconstructed forest")
        return cls(coarse, detail)


def _vector(obj: object) -> Vector:
    if not isinstance(obj, (tuple, list)) or len(obj) != 3 or any(
            isinstance(z, bool) or not isinstance(z, (int, float)) or not math.isfinite(z)
            for z in obj):
        raise StreamError("invalid categorical feature vector")
    return float(obj[0]), float(obj[1]), float(obj[2])


def analyze_vectors(rows: Sequence[Sequence[float]], forest: Forest) -> Coefficients:
    """Orthogonal forest analysis of arbitrary real three-coordinate feature vectors."""
    if len(rows) != forest.token_count:
        raise ValueError("number of feature vectors must equal token count")
    z = [list(_vector(row)) for row in rows]
    detail: list[Vector] = []
    for merge in forest.merges:
        u, v = merge.parent, merge.child
        alpha = math.sqrt(merge.parent_size / merge.size)
        beta = math.sqrt(merge.child_size / merge.size)
        child = _transposed(z[v], merge.parent_to_child)
        detail.append(tuple(-beta * z[u][i] + alpha * child[i] for i in range(3)))
        z[u] = [alpha * z[u][i] + beta * child[i] for i in range(3)]
    return Coefficients(tuple(tuple(z[i]) for i in forest.roots), tuple(detail))


def analyze(features: Sequence[str], forest: Forest) -> Coefficients:
    """Analyze categorical Number labels as one-hot numerical feature fields."""
    rows = []
    for feature in features:
        if feature not in FEATURE_INDEX:
            raise ValueError(f"unknown grammatical feature label: {feature}")
        row = [0.0, 0.0, 0.0]
        row[FEATURE_INDEX[feature]] = 1.0
        rows.append(row)
    return analyze_vectors(rows, forest)


def synthesize_vectors(coefficients: Coefficients, forest: Forest) -> list[Vector]:
    """Numerical inverse before any categorical indicator decisions."""
    if len(coefficients.coarse) != len(forest.roots) or len(coefficients.detail) != len(forest.merges):
        raise StreamError("coefficient lengths do not match forest")
    z = [[0.0, 0.0, 0.0] for _ in range(forest.token_count)]
    for index, value in zip(forest.roots, coefficients.coarse):
        z[index] = list(value)
    for merge, d in zip(reversed(forest.merges), reversed(coefficients.detail)):
        u, v = merge.parent, merge.child
        alpha = math.sqrt(merge.parent_size / merge.size)
        beta = math.sqrt(merge.child_size / merge.size)
        s = z[u]
        z[u] = [alpha * s[i] - beta * d[i] for i in range(3)]
        z[v] = _forward([beta * s[i] + alpha * d[i] for i in range(3)], merge.parent_to_child)
    return [tuple(v) for v in z]


def synthesize(coefficients: Coefficients, forest: Forest, *, tolerance: float = 1e-7) -> list[str]:
    """Synthesize categorical labels and reject non-indicator output."""
    z = synthesize_vectors(coefficients, forest)
    labels = []
    for vector in z:
        arg = max(range(3), key=lambda j: vector[j])
        if max(abs(z - (1.0 if i == arg else 0.0)) for i, z in enumerate(vector)) > tolerance:
            raise StreamError("synthesized grammatical vector is not a categorical indicator")
        labels.append(FEATURE_LABELS[arg])
    return labels


def parseval_error(features: Sequence[str], coeffs: Coefficients) -> float:
    """Relative Number-channel energy discrepancy."""
    return abs(len(features) - coeffs.energy) / max(1, len(features))


def detail_by_merge_size(coeffs: Coefficients, forest: Forest) -> dict[int, float]:
    """Total squared detail energy grouped by number of merged leaf positions."""
    energy = {}
    for merge, d in zip(forest.merges, coeffs.detail):
        energy[merge.size] = energy.get(merge.size, 0.0) + sum(v * v for v in d)
    return dict(sorted(energy.items()))
