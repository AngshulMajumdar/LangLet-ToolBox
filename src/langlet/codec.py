"""Reversible Unicode/text codec with grammar-relative Number multiresolution."""

from __future__ import annotations
from dataclasses import dataclass
import json
from pathlib import Path
import re
import zlib
from typing import Any, Optional, Sequence, Union

from .categorical import path_for, read_path
from .constants import (BYTE_END, FEATURE_INDEX, MAGIC_COMPRESSED, MAGIC_JSON,
                        POS_TERMINATOR, STREAM_FORMAT, STREAM_VERSION)
from .errors import StreamError
from .forest import Forest, build_forest
from .model import LangLetModel
from .wavelets import Coefficients, analyze, detail_by_merge_size, parseval_error, synthesize

TOKENIZER_ID = "unicode-runs-v1"
_TOKENIZER = re.compile(r"\s+|\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Reversible tokenizer: retains maximal word/whitespace runs and punctuation."""
    if not isinstance(text, str):
        raise TypeError("text must be a Unicode string")
    parts = _TOKENIZER.findall(text)
    if "".join(parts) != text:
        raise StreamError("reversible tokenizer failed to cover input")
    return parts


@dataclass(frozen=True)
class Packet:
    """The portable encoded stream; not a probabilistic or compressed bit rate."""
    model_id: str
    mode: str
    token_count: int
    pos: list[float]
    number: dict
    lexical: list[float]
    utf8: list[float]

    def to_dict(self) -> dict:
        return {
            "format": STREAM_FORMAT,
            "version": STREAM_VERSION,
            "model_id": self.model_id,
            "mode": self.mode,
            "tokenizer": TOKENIZER_ID if self.mode == "text" else None,
            "token_count": self.token_count,
            "streams": {"pos": self.pos, "number": self.number,
                        "lexical": self.lexical, "utf8": self.utf8},
        }

    @classmethod
    def from_dict(cls, obj: object) -> "Packet":
        if not isinstance(obj, dict):
            raise StreamError("packet is not a JSON object")
        try:
            if obj["format"] != STREAM_FORMAT or obj["version"] != STREAM_VERSION:
                raise StreamError("unsupported LangLet stream version")
            mode = obj["mode"]
            if mode not in ("text", "tokens"):
                raise StreamError("unsupported stream mode")
            if mode == "text" and obj["tokenizer"] != TOKENIZER_ID:
                raise StreamError("unsupported reversible tokenizer")
            count = obj["token_count"]
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise StreamError("invalid token count")
            identity = obj["model_id"]
            if not isinstance(identity, str) or len(identity) != 64 or any(x not in "0123456789abcdef" for x in identity):
                raise StreamError("invalid model fingerprint")
            streams = obj["streams"]
            if not isinstance(streams, dict) or set(streams) != {"pos", "number", "lexical", "utf8"}:
                raise StreamError("invalid stream structure")
            for k in ("pos", "lexical", "utf8"):
                if not isinstance(streams[k], list):
                    raise StreamError(f"{k} must be a list of coefficients")
            if not isinstance(streams["number"], dict):
                raise StreamError("number coefficients must be a JSON object")
            return cls(identity, mode, count, streams["pos"], streams["number"],
                       streams["lexical"], streams["utf8"])
        except (KeyError, TypeError, ValueError) as exc:
            if isinstance(exc, StreamError):
                raise
            raise StreamError(f"invalid encoded stream: {exc}") from exc

    def to_bytes(self, *, compress: bool = True) -> bytes:
        try:
            json_bytes = json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"),
                                    allow_nan=False).encode("utf-8")
        except (TypeError, ValueError) as exc:
            raise StreamError(f"cannot serialize stream: {exc}") from exc
        return MAGIC_COMPRESSED + zlib.compress(json_bytes, level=9) if compress else MAGIC_JSON + json_bytes

    @classmethod
    def from_bytes(cls, data: bytes, *, max_decoded_bytes: int = 256 * 1024 * 1024) -> "Packet":
        if not isinstance(data, bytes):
            raise TypeError("encoded packet must be bytes")
        if data.startswith(MAGIC_COMPRESSED):
            try:
                decompressor = zlib.decompressobj()
                raw = decompressor.decompress(data[len(MAGIC_COMPRESSED):], max_decoded_bytes + 1)
                if len(raw) > max_decoded_bytes or not decompressor.eof or decompressor.unused_data:
                    raise StreamError("invalid compressed stream or expansion limit exceeded")
            except zlib.error as exc:
                raise StreamError(f"invalid compressed LangLet packet: {exc}") from exc
        elif data.startswith(MAGIC_JSON):
            raw = data[len(MAGIC_JSON):]
            if len(raw) > max_decoded_bytes:
                raise StreamError("packet size limit exceeded")
        else:
            raise StreamError("unrecognized LangLet packet magic")
        try:
            return cls.from_dict(json.loads(raw.decode("utf-8")))
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise StreamError(f"invalid stream JSON: {exc}") from exc

    def save(self, path: Union[str, Path], *, compress: bool = True) -> None:
        Path(path).write_bytes(self.to_bytes(compress=compress))

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Packet":
        return cls.from_bytes(Path(path).read_bytes())


class LangLet:
    """Lossless grammar-relative language-symbol transform.

    ``LangLet()`` provides a bundled small starter model for convenience.
    For domain-specific use, train a model with LangLetModel.train_from_conllu().
    """

    def __init__(self, model: Optional[LangLetModel] = None):
        self.model = model if model is not None else LangLetModel.starter()
        self._rank = {key: {word: i for i, word in enumerate(forms)}
                      for key, forms in self.model.lexical_groups.items()}

    def encode(self, text: str) -> Packet:
        return self._encode_tokens(tokenize(text), mode="text")

    def encode_tokens(self, tokens: Sequence[str]) -> Packet:
        if isinstance(tokens, str):
            raise TypeError("pass a sequence of tokens, not a string, to encode_tokens")
        return self._encode_tokens(list(tokens), mode="tokens")

    def _encode_tokens(self, tokens: Sequence[str], *, mode: str) -> Packet:
        if any(not isinstance(t, str) or not t for t in tokens):
            raise ValueError("tokens must all be nonempty Unicode strings")
        model = self.model
        pos, number = zip(*(model.features(w) for w in tokens)) if tokens else ((), ())
        alph = model.pos_alphabet
        idx = {x: i for i, x in enumerate(alph)}
        pos_stream: list[float] = []
        for p in list(pos) + [POS_TERMINATOR]:
            pos_stream.extend(path_for(idx[p], len(alph)))

        forest = build_forest(pos, model)
        grammatical = analyze(number, forest)
        lexical: list[float] = []
        literal_bytes: list[float] = []
        # Lexical alphabets are the frozen ordered fibre plus an implicit ESC leaf.
        for word, p, num in zip(tokens, pos, number):
            group = model.lexical_alphabet(p, num)
            rank = self._rank.get((p, num), {}).get(word, len(group))  # ESC when absent
            lexical.extend(path_for(rank, len(group) + 1))
            if rank == len(group):
                for byte in word.encode("utf-8"):
                    literal_bytes.extend(path_for(byte, 257))
                literal_bytes.extend(path_for(BYTE_END, 257))
        return Packet(model.fingerprint, mode, len(tokens), pos_stream, grammatical.to_dict(),
                      lexical, literal_bytes)

    def _restore(self, packet: Packet) -> tuple[list[str], list[str], list[str], Forest, Coefficients]:
        if not isinstance(packet, Packet):
            raise TypeError("decode requires a LangLet Packet")
        model = self.model
        if packet.model_id != model.fingerprint:
            raise StreamError("model fingerprint mismatch: use the exact model that encoded this packet")
        alph = model.pos_alphabet
        pos: list[str] = []
        at = 0
        # The explicit POS EOS is checked against token_count to avoid unbounded loops.
        for j in range(packet.token_count + 1):
            rank, at = read_path(packet.pos, at, len(alph))
            symbol = alph[rank]
            if j < packet.token_count:
                if symbol == POS_TERMINATOR:
                    raise StreamError("premature POS terminator")
                pos.append(symbol)
            elif symbol != POS_TERMINATOR:
                raise StreamError("missing POS terminator")
        if at != len(packet.pos):
            raise StreamError("trailing coefficients after POS terminator")

        forest = build_forest(pos, model)
        number_coeffs = Coefficients.from_dict(packet.number, forest)
        numbers = synthesize(number_coeffs, forest)
        words: list[str] = []
        at, bt = 0, 0
        for p, num in zip(pos, numbers):
            group = model.lexical_alphabet(p, num)
            rank, at = read_path(packet.lexical, at, len(group) + 1)
            if rank < len(group):
                word = group[rank]
            else:
                b = bytearray()
                for _ in range(16 * 1024 * 1024 + 1):
                    value, bt = read_path(packet.utf8, bt, 257)
                    if value == BYTE_END:
                        break
                    if len(b) >= 16 * 1024 * 1024:
                        raise StreamError("literal byte sequence exceeds 16 MiB")
                    b.append(value)
                else:
                    raise StreamError("unterminated UTF-8 literal")
                try:
                    word = b.decode("utf-8")
                except UnicodeError as exc:
                    raise StreamError(f"invalid escaped UTF-8: {exc}") from exc
                if not word:
                    raise StreamError("invalid empty literal word")
            # Protect decoder synchronization against corrupted rank streams.
            if model.features(word) != (p, num):
                raise StreamError("decoded surface form does not agree with transmitted POS/Number")
            words.append(word)
        if at != len(packet.lexical) or bt != len(packet.utf8):
            raise StreamError("trailing lexical or literal-byte coefficients")
        if packet.mode == "text" and words != tokenize("".join(words)):
            raise StreamError("decoded text violates its tokenizer specification")
        return words, pos, numbers, forest, number_coeffs

    def decode(self, packet: Packet) -> Union[str, list[str]]:
        words = self._restore(packet)[0]
        return "".join(words) if packet.mode == "text" else words

    def decode_tokens(self, packet: Packet) -> list[str]:
        return self._restore(packet)[0]

    def decode_text(self, packet: Packet) -> str:
        if packet.mode != "text":
            raise StreamError("token-array packets do not contain reversible text boundaries")
        return "".join(self._restore(packet)[0])

    def inspect(self, packet: Packet) -> dict:
        """Diagnostic summary for a stream (no paper-specific benchmark fields)."""
        tokens, pos, numbers, forest, coeffs = self._restore(packet)
        sizes = forest.component_sizes()
        counts = {"1": sum(x == 1 for x in sizes),
                  "2": sum(x == 2 for x in sizes),
                  "3+": sum(x >= 3 for x in sizes)}
        return {
            "format": STREAM_FORMAT,
            "mode": packet.mode,
            "tokens": len(tokens),
            "forest_edges": len(forest.edges),
            "components": len(forest.roots),
            "components_by_size": counts,
            "known_number_tokens": sum(x != "UNK" for x in numbers),
            "number_parseval_relative_error": parseval_error(numbers, coeffs),
            "detail_energy_by_merge_size": detail_by_merge_size(coeffs, forest),
            "model_id": self.model.fingerprint,
        }
