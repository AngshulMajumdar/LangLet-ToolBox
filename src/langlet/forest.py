"""Decoder-synchronous grammatical forest and its deterministic postorder."""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Dict, List, Sequence, Tuple
from .model import LangLetModel


@dataclass(frozen=True)
class Edge:
    head: int
    dependent: int
    relation: str


@dataclass(frozen=True)
class Merge:
    parent: int
    child: int
    parent_size: int
    child_size: int
    # Permutation from parent local feature frame into child local frame.
    parent_to_child: Tuple[int, int, int]

    @property
    def size(self) -> int:
        return self.parent_size + self.child_size


@dataclass(frozen=True)
class Forest:
    token_count: int
    roots: Tuple[int, ...]
    edges: Tuple[Edge, ...]
    merges: Tuple[Merge, ...]

    def component_sizes(self) -> Tuple[int, ...]:
        return tuple(_component_sizes(self))


def _component_sizes(forest: Forest) -> List[int]:
    n = forest.token_count
    root = list(range(n))
    size = [1] * n
    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i
    for edge in forest.edges:
        a, b = find(edge.head), find(edge.dependent)
        if a != b:
            root[a] = b
            size[b] += size[a]
    return [size[i] for i in range(n) if root[i] == i]


def build_forest(pos: Sequence[str], model: LangLetModel) -> Forest:
    """Greedy directed forest from POS and frozen grammar rules only.

    The test-time word forms, feature Number labels, and gold heads/relations
    are deliberately NOT arguments to this function.
    """
    n = len(pos)
    if n == 0:
        return Forest(0, (), (), ())
    by_dep: dict[str, list] = {}
    for rule in model.rules:
        by_dep.setdefault(rule.dependent_pos, []).append(rule)
    candidates: list[tuple[float, int, int, str]] = []
    distance = model.config.max_head_distance
    for dep, dp in enumerate(pos):
        for rule in by_dep.get(dp, ()):
            for head in range(max(0, dep - distance), min(n, dep + distance + 1)):
                if head == dep or pos[head] != rule.head_pos:
                    continue
                if (head > dep) != rule.head_on_right:
                    continue
                score = math.log1p(rule.support) * rule.agreement - model.config.distance_penalty * abs(head - dep)
                candidates.append((score, head, dep, rule.relation))
    # Stable, specified tie breaking: Python tuple order descending.
    candidates.sort(reverse=True)
    union_parent = list(range(n))
    one_head: set[int] = set()
    edges: list[Edge] = []

    def find(i: int) -> int:
        while union_parent[i] != i:
            union_parent[i] = union_parent[union_parent[i]]
            i = union_parent[i]
        return i

    for _, head, dep, rel in candidates:
        if dep in one_head:
            continue
        a, b = find(head), find(dep)
        if a == b:
            continue
        union_parent[a] = b
        one_head.add(dep)
        edges.append(Edge(head, dep, rel))

    adjacency: list[list[int]] = [[] for _ in range(n)]
    directed: dict[tuple[int, int], Edge] = {}
    for edge in edges:
        adjacency[edge.head].append(edge.dependent)
        adjacency[edge.dependent].append(edge.head)
        directed[(min(edge.head, edge.dependent), max(edge.head, edge.dependent))] = edge
    for ns in adjacency:
        ns.sort()

    # Iterative DFS avoids Python recursion limits on long text streams.
    visited: set[int] = set()
    sizes = [1] * n
    roots: list[int] = []
    merges: list[Merge] = []
    for origin in range(n):
        if origin in visited:
            continue
        roots.append(origin)
        # (node, parent, exiting); visited as soon as entered
        stack = [(origin, -1, False)]
        while stack:
            u, parent, exiting = stack.pop()
            if not exiting:
                if u in visited:
                    continue
                visited.add(u)
                stack.append((u, parent, True))
                for child in reversed(adjacency[u]):
                    if child != parent and child not in visited:
                        stack.append((child, u, False))
            elif parent != -1:
                edge = directed[(min(parent, u), max(parent, u))]
                perm = model.transport(edge.relation)
                if edge.head != parent:
                    # Edge is u -> parent; express parent -> u by inverse.
                    inverse = [0, 0, 0]
                    for i, j in enumerate(perm):
                        inverse[j] = i
                    perm = tuple(inverse)
                merges.append(Merge(parent, u, sizes[parent], sizes[u], tuple(perm)))
                sizes[parent] += sizes[u]
    assert len(merges) == len(edges) == n - len(roots)
    return Forest(n, tuple(roots), tuple(edges), tuple(merges))
