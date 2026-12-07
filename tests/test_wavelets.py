import math
import random
import pytest
from langlet import (LangLet, LangLetModel, analyze, analyze_vectors,
                     build_forest, parseval_error, synthesize, synthesize_vectors)


def assert_vectors_close(a, b, abs=2e-11):
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert x == pytest.approx(y, abs=abs)


def test_vanishing_and_multiscale_counterfactual(trained):
    p = ["DET", "NOUN", "VERB"]
    forest = build_forest(p, trained)
    assert len(forest.roots) == 1 and len(forest.merges) == 2
    initial = analyze(["Plur", "Plur", "Plur"], forest)
    assert all(sum(x*x for x in z) < 1e-12 for z in initial.detail)
    edited = analyze(["Sing", "Plur", "Plur"], forest)
    k = 3
    delta_energy = sum(sum((b-a)**2 for a, b in zip(d0, d1))
                       for d0, d1 in zip(initial.detail, edited.detail))
    coarse_delta = sum(sum((b-a)**2 for a, b in zip(s0, s1))
                       for s0, s1 in zip(initial.coarse, edited.coarse))
    assert delta_energy == pytest.approx(2*(1-1/k), abs=1e-12)
    assert coarse_delta == pytest.approx(2/k, abs=1e-12)
    assert synthesize(edited, forest) == ["Sing", "Plur", "Plur"]


def test_arbitrary_numerical_orthogonal_roundtrip(trained):
    forest = build_forest(["DET", "NOUN", "VERB", "NOUN", "VERB", "DET", "NOUN"], trained)
    r = random.Random(123)
    matrix = [[r.uniform(-2, 2) for _ in range(3)] for _ in range(7)]
    co = analyze_vectors(matrix, forest)
    restored = synthesize_vectors(co, forest)
    assert_vectors_close(restored, matrix)
    ein = sum(sum(x*x for x in row) for row in matrix)
    assert co.energy == pytest.approx(ein, rel=1e-12)


def test_nonidentity_transports_reversible(trained):
    model = trained.with_transports({"nsubj": {"Sing": "Plur", "Plur": "Sing", "UNK": "UNK"}})
    forest = build_forest(["DET", "NOUN", "VERB"], model)
    assert len(forest.merges) == 2
    labels = ["Sing", "Sing", "Sing"]
    co = analyze(labels, forest)
    assert synthesize(co, forest) == labels
    assert parseval_error(labels, co) <= 1e-12
    # head-on-left grammar transport is also invertible.
    opposite = model.with_transports({"det": {"Sing": "Plur", "Plur": "Sing", "UNK": "UNK"}})
    forest2 = build_forest(["DET", "NOUN", "VERB"], opposite)
    co2 = analyze(labels, forest2)
    assert synthesize(co2, forest2) == labels


def test_large_sentence_does_not_recurse(trained):
    tags = ["DET", "NOUN", "VERB"] * 1200
    forest = build_forest(tags, trained)
    assert len(forest.roots) + len(forest.merges) == len(tags)
    labels = ["Plur"] * len(tags)
    assert synthesize(analyze(labels, forest), forest) == labels


def test_zero_length_forest(trained):
    forest = build_forest([], trained)
    assert analyze([], forest).coarse == ()
    assert synthesize(analyze([], forest), forest) == []
