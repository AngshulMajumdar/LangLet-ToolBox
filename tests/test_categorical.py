import math
import pytest
from langlet.categorical import path_for, read_path
from langlet.errors import StreamError


def test_uniform_categorical_paths_exhaustively():
    for alphabet_size in list(range(1, 70)) + [257, 513, 1024]:
        symbols = range(alphabet_size) if alphabet_size < 100 else [0, 1, 127, alphabet_size - 1]
        for i in symbols:
            coeffs = path_for(i, alphabet_size)
            found, at = read_path(coeffs, 0, alphabet_size)
            assert found == i and at == len(coeffs)
            assert len(coeffs) <= 1 + math.ceil(math.log2(alphabet_size))
            assert coeffs[0] == pytest.approx(1 / math.sqrt(alphabet_size))


def test_categorical_multiple_symbols_self_delimiting():
    tokens = [1, 10, 0, 13, 4]
    concat = sum((path_for(i, 17) for i in tokens), [])
    at = 0
    got = []
    for _ in tokens:
        symbol, at = read_path(concat, at, 17)
        got.append(symbol)
    assert got == tokens and at == len(concat)


def test_categorical_corruptions_detected():
    p = path_for(7, 16)
    with pytest.raises(StreamError):
        read_path(p[:-1], 0, 16)
    wrong = p.copy()
    wrong[1] *= 0.5
    with pytest.raises(StreamError):
        read_path(wrong, 0, 16)
    wrong = p.copy()
    wrong[0] = float("nan")
    with pytest.raises(StreamError):
        read_path(wrong, 0, 16)
    wrong = p.copy()
    wrong[0] = True
    with pytest.raises(StreamError):
        read_path(wrong, 0, 16)
