"""Immutable training-derived POS, Number, vocabulary, and grammar-rule tables."""

from __future__ import annotations
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
import hashlib
from importlib import resources
import json
import math
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from .conllu import Sentence, iter_conllu
from .constants import (FEATURE_INDEX, FEATURE_LABELS, MODEL_FORMAT,
                        MODEL_VERSION, POS_TERMINATOR, UNKNOWN)
from .errors import ModelError

_ALLOWED_RELATIONS = frozenset(("amod", "nsubj", "det", "aux", "cop"))
_IDENTITY = (0, 1, 2)


def _canonical(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True)
class TrainingConfig:
    min_pos_count: int = 2
    pos_confidence: float = 0.8
    min_number_count: int = 2
    number_confidence: float = 0.9
    min_rule_support: int = 100
    min_rule_agreement: float = 0.9
    min_direction_dominance: float = 0.66
    max_head_distance: int = 5
    distance_penalty: float = 1.25
    relations: tuple[str, ...] = ("amod", "nsubj", "det", "aux", "cop")

    def __post_init__(self) -> None:
        for name in ("min_pos_count", "min_number_count", "min_rule_support",
                     "max_head_distance"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("pos_confidence", "number_confidence", "min_rule_agreement",
                     "min_direction_dominance"):
            if not isinstance(getattr(self, name), (int, float)) or not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must belong to [0,1]")
        if not math.isfinite(self.distance_penalty) or self.distance_penalty < 0:
            raise ValueError("distance_penalty must be finite and nonnegative")
        if not self.relations or any(not isinstance(x, str) or not x for x in self.relations):
            raise ValueError("relations must contain names")

    def to_dict(self) -> dict:
        return {name: list(value) if name == "relations" else value
                for name, value in vars(self).items()}

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingConfig":
        data = dict(data)
        if "relations" in data:
            data["relations"] = tuple(data["relations"])
        return cls(**data)


@dataclass(frozen=True)
class Rule:
    relation: str
    head_pos: str
    dependent_pos: str
    head_on_right: bool
    support: int
    agreement: float

    def to_dict(self) -> dict:
        return vars(self).copy()


@dataclass
class LangLetModel:
    """A frozen model. All vocabulary/model state is explicitly serialized.

    Built-in demo available with ``LangLetModel.starter()``; production usage
    should train on the user's own annotated CoNLL-U corpus.
    """
    pos_map: Dict[str, str]
    number_map: Dict[Tuple[str, str], str]
    lexical_groups: Dict[Tuple[str, str], Tuple[str, ...]]
    rules: Tuple[Rule, ...]
    config: TrainingConfig = field(default_factory=TrainingConfig)
    transports: Dict[str, Tuple[int, int, int]] = field(default_factory=dict)
    training_sentences: int = 0
    training_tokens: int = 0

    def __post_init__(self) -> None:
        self.pos_map = dict(self.pos_map)
        self.number_map = dict(self.number_map)
        self.lexical_groups = {k: tuple(v) for k, v in self.lexical_groups.items()}
        self.rules = tuple(self.rules)
        self.transports = {k: tuple(v) for k, v in self.transports.items()}
        self.validate()

    def validate(self) -> None:
        if any(not isinstance(w, str) or not isinstance(p, str) or w != w.casefold()
               for w, p in self.pos_map.items()):
            raise ModelError("invalid case-folded POS dictionary")
        if any(not isinstance(w, str) or w != w.casefold() or not isinstance(p, str)
               or v not in FEATURE_INDEX for (w, p), v in self.number_map.items()):
            raise ModelError("invalid Number dictionary")
        if any(not isinstance(k, tuple) or len(k) != 2 or
               k[1] not in FEATURE_INDEX or
               not isinstance(group, tuple) or len(set(group)) != len(group) or
               tuple(sorted(group)) != group
               for k, group in self.lexical_groups.items()):
            raise ModelError("invalid lexical fibre groups or alphabet ordering")
        for key, group in self.lexical_groups.items():
            if any(self.features(word) != key for word in group):
                raise ModelError("lexical group does not match frozen feature lookup")
        for rule in self.rules:
            if (not rule.relation or not rule.head_pos or not rule.dependent_pos or
                rule.support < 1 or not 0 <= rule.agreement <= 1 or
                not isinstance(rule.head_on_right, bool)):
                raise ModelError("invalid trained grammatical rule")
        for relation, mapping in self.transports.items():
            if not isinstance(relation, str) or tuple(sorted(mapping)) != _IDENTITY or mapping[2] != 2:
                raise ModelError("feature transport must permute categories and fix UNK")
        if self.training_sentences < 0 or self.training_tokens < 0:
            raise ModelError("negative training metadata")

    @property
    def pos_alphabet(self) -> tuple[str, ...]:
        labels = sorted(set(self.pos_map.values()) | {UNKNOWN})
        if POS_TERMINATOR in labels:
            raise ModelError("reserved POS end marker occurs in model labels")
        return tuple(labels) + (POS_TERMINATOR,)

    def features(self, word: str) -> Tuple[str, str]:
        if not isinstance(word, str):
            raise TypeError("word must be a string")
        casefold = word.casefold()
        pos = self.pos_map.get(casefold, UNKNOWN)
        number = self.number_map.get((casefold, pos), UNKNOWN)
        return pos, number

    def lexical_alphabet(self, pos: str, number: str) -> tuple[str, ...]:
        # ESC is implicit, after all available literal training forms.
        return self.lexical_groups.get((pos, number), ())

    def transport(self, relation: str) -> tuple[int, int, int]:
        """Map feature index from head frame into dependent frame."""
        return self.transports.get(relation, _IDENTITY)

    def with_transports(self, replacements: Mapping[str, Mapping[str, str]]) -> "LangLetModel":
        """Return a copy with admissible feature permutations, never modifying this model."""
        tr = dict(self.transports)
        for rel, permutation in replacements.items():
            if set(permutation) != set(FEATURE_LABELS) or set(permutation.values()) != set(FEATURE_LABELS):
                raise ModelError("transport must be a permutation of Sing, Plur, UNK")
            if permutation[UNKNOWN] != UNKNOWN:
                raise ModelError("UNK must be fixed under grammatical transport")
            tr[rel] = tuple(FEATURE_INDEX[permutation[x]] for x in FEATURE_LABELS)
        return replace(self, transports=tr)

    def to_dict(self) -> dict:
        return {
            "format": MODEL_FORMAT,
            "version": MODEL_VERSION,
            "config": self.config.to_dict(),
            "pos_map": [[w, p] for w, p in sorted(self.pos_map.items())],
            "number_map": [[w, p, a] for (w, p), a in sorted(self.number_map.items())],
            "lexical_groups": [[p, a, list(xs)] for (p, a), xs in sorted(self.lexical_groups.items())],
            "rules": [r.to_dict() for r in sorted(self.rules, key=lambda z:
                      (z.relation, z.head_pos, z.dependent_pos, z.head_on_right))],
            "transports": [[k, list(v)] for k, v in sorted(self.transports.items())],
            "training_sentences": self.training_sentences,
            "training_tokens": self.training_tokens,
        }

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict()).encode("utf-8")).hexdigest()

    def save(self, path: Union[str, Path]) -> None:
        Path(path).write_bytes((_canonical(self.to_dict()) + "\n").encode("utf-8"))

    @classmethod
    def from_dict(cls, obj: dict) -> "LangLetModel":
        try:
            if obj["format"] != MODEL_FORMAT or obj["version"] != MODEL_VERSION:
                raise ModelError("unsupported model format or version")
            return cls(
                pos_map=dict(obj["pos_map"]),
                number_map={(w, p): a for w, p, a in obj["number_map"]},
                lexical_groups={(p, a): tuple(group) for p, a, group in obj["lexical_groups"]},
                rules=tuple(Rule(**r) for r in obj["rules"]),
                config=TrainingConfig.from_dict(obj["config"]),
                transports={rel: tuple(perm) for rel, perm in obj.get("transports", [])},
                training_sentences=int(obj.get("training_sentences", 0)),
                training_tokens=int(obj.get("training_tokens", 0)),
            )
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ModelError(f"invalid LangLet model: {exc}") from exc

    @classmethod
    def load(cls, path: Union[str, Path]) -> "LangLetModel":
        try:
            return cls.from_dict(json.loads(Path(path).read_bytes().decode("utf-8")))
        except (UnicodeError, ValueError, OSError) as exc:
            if isinstance(exc, ModelError):
                raise
            raise ModelError(f"cannot read model: {exc}") from exc

    @classmethod
    def starter(cls) -> "LangLetModel":
        """Load the bundled small demonstration model (not a production parser)."""
        raw = resources.files("langlet").joinpath("data/starter.llmodel").read_text(encoding="utf-8")
        return cls.from_dict(json.loads(raw))

    @classmethod
    def train_from_conllu(cls, paths: Iterable[Union[str, Path]],
                          *, config: Optional[TrainingConfig] = None) -> "LangLetModel":
        return cls.train(iter_conllu(paths), config=config)

    @classmethod
    def train(cls, sentences: Iterable[Sentence], *,
              config: Optional[TrainingConfig] = None) -> "LangLetModel":
        """Train deterministic majority dictionaries and relation templates."""
        cfg = config or TrainingConfig()
        pos_counts: dict[str, Counter[str]] = defaultdict(Counter)
        number_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        supports: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
        directions: dict[tuple[str, str, str], list[int]] = defaultdict(lambda: [0, 0])
        forms: set[str] = set()
        ns, nt = 0, 0
        for sentence in sentences:
            ns += 1
            tokens = sentence.tokens
            nt += len(tokens)
            ids = {token.identifier: token for token in tokens}
            for t in tokens:
                forms.add(t.form)
                pos_counts[t.form.casefold()][t.upos] += 1
                if t.number in ("Sing", "Plur"):
                    number_counts[(t.form.casefold(), t.upos)][t.number] += 1
                h = ids.get(t.head)
                if h is None:
                    continue
                key = (t.relation.split(":", 1)[0], h.upos, t.upos)
                directions[key][1 if h.identifier > t.identifier else 0] += 1
                if t.number in ("Sing", "Plur") and h.number in ("Sing", "Plur"):
                    supports[key][0] += 1
                    supports[key][1] += int(t.number == h.number)
        pos_map = {}
        for w, c in pos_counts.items():
            p, hits = c.most_common(1)[0]
            pos_map[w] = p if hits >= cfg.min_pos_count and hits / sum(c.values()) >= cfg.pos_confidence else UNKNOWN
        num_map = {}
        for k, c in number_counts.items():
            a, hits = c.most_common(1)[0]
            if hits >= cfg.min_number_count and hits / sum(c.values()) >= cfg.number_confidence:
                num_map[k] = a
        groups: dict[tuple[str, str], set[str]] = defaultdict(set)
        for w in forms:
            p = pos_map.get(w.casefold(), UNKNOWN)
            groups[(p, num_map.get((w.casefold(), p), UNKNOWN))].add(w)
        rules = []
        for (rel, head_pos, dep_pos), (n, agrees) in supports.items():
            if rel not in cfg.relations or n < cfg.min_rule_support:
                continue
            agreement = agrees / n
            if agreement < cfg.min_rule_agreement:
                continue
            left, right = directions[(rel, head_pos, dep_pos)]
            if not left + right:
                continue
            fraction_right = right / (left + right)
            if max(fraction_right, 1 - fraction_right) < cfg.min_direction_dominance:
                continue
            rules.append(Rule(rel, head_pos, dep_pos, fraction_right > 0.5, n, agreement))
        return cls(pos_map=pos_map, number_map=num_map,
                   lexical_groups={k: tuple(sorted(v)) for k, v in groups.items()},
                   rules=tuple(rules), config=cfg, training_sentences=ns, training_tokens=nt)
