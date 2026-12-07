"""Minimal, dependency-free Universal Dependencies CoNLL-U reader."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from itertools import chain
from typing import Iterable, Iterator, Optional, Sequence, TextIO, Union


@dataclass(frozen=True)
class Token:
    identifier: int
    form: str
    lemma: str
    upos: str
    number: Optional[str]
    head: Optional[int]  # UD token ID; 0 represents the artificial root
    relation: str


@dataclass(frozen=True)
class Sentence:
    tokens: tuple[Token, ...]
    document_id: Optional[str] = None


def parse_conllu_lines(lines: Iterable[str]) -> Iterator[Sentence]:
    """Yield sentences. Multiword-token lines and decimal empty nodes are skipped."""
    current: list[Token] = []
    document_id: Optional[str] = None
    for line in chain(lines, [""]):
        line = line.rstrip("\r\n")
        if line.startswith("# newdoc id ="):
            document_id = line.split("=", 1)[1].strip()
        if not line:
            if current:
                yield Sentence(tuple(current), document_id)
                current = []
            continue
        if line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 10:
            raise ValueError("each CoNLL-U token record must have 10 tab-delimited fields")
        tid = parts[0]
        if "-" in tid or "." in tid:
            continue
        if not tid.isdecimal():
            raise ValueError("invalid CoNLL-U token ID")
        head = int(parts[6]) if parts[6].isdecimal() else None
        number = None
        if parts[5] != "_":
            for entry in parts[5].split("|"):
                if entry.startswith("Number="):
                    v = entry.partition("=")[2]
                    number = v if v in ("Sing", "Plur") else None
                    break
        current.append(Token(int(tid), parts[1], parts[2], parts[3], number,
                             head, parts[7].split(":", 1)[0]))


def iter_conllu(paths: Iterable[Union[str, Path]]) -> Iterator[Sentence]:
    for path in paths:
        with open(path, "r", encoding="utf-8", newline="") as handle:
            yield from parse_conllu_lines(handle)
