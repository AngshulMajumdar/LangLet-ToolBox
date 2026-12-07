"""Command line entrypoint: python -m langlet / langlet."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
from typing import Optional, Sequence

from . import __version__
from .codec import LangLet, Packet
from .errors import LangLetError
from .model import LangLetModel, TrainingConfig


def _load_model(path: Optional[str]) -> LangLetModel:
    return LangLetModel.load(path) if path else LangLetModel.starter()


def _plain_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="langlet",
        description="CPU-only lossless grammar-relative symbolic transforms")
    parser.add_argument("--version", action="version", version="%(prog)s " + __version__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train", help="learn a reusable grammar/vocabulary model from CoNLL-U")
    train.add_argument("conllu", nargs="+", help="UD-format CoNLL-U training files")
    train.add_argument("-o", "--output", required=True, help="destination .llmodel JSON")
    train.add_argument("--min-rule-support", type=int, default=100)
    train.add_argument("--min-rule-agreement", type=float, default=0.9)
    train.add_argument("--min-direction-dominance", type=float, default=0.66)
    train.add_argument("--min-pos-count", type=int, default=2)
    train.add_argument("--min-number-count", type=int, default=2)

    init = sub.add_parser("starter", help="save the included small demonstration model")
    init.add_argument("-o", "--output", required=True)

    enc = sub.add_parser("encode", help="encode reversible UTF-8 text to an .llz stream")
    enc.add_argument("--model", help="path to .llmodel (default: included starter model)")
    data = enc.add_mutually_exclusive_group(required=True)
    data.add_argument("-i", "--input", help="UTF-8 input text file")
    data.add_argument("-t", "--text", help="literal text string")
    enc.add_argument("-o", "--output", required=True, help="destination .llz stream")
    enc.add_argument("--no-compress", action="store_true", help="write tagged JSON instead of zlib")

    dec = sub.add_parser("decode", help="decode an .llz stream back to UTF-8")
    dec.add_argument("--model", help="same .llmodel used for encoding")
    dec.add_argument("-i", "--input", required=True)
    dec.add_argument("-o", "--output", help="write raw UTF-8 bytes to a file (otherwise stdout)")

    analyze = sub.add_parser("analyze", help="inspect grammar coefficients for a text without saving a packet")
    analyze.add_argument("--model", help="path to .llmodel (default: starter)")
    adata = analyze.add_mutually_exclusive_group(required=True)
    adata.add_argument("-i", "--input", help="UTF-8 text file")
    adata.add_argument("-t", "--text", help="literal text")

    inspect = sub.add_parser("inspect", help="print model or packet structural information")
    inspect.add_argument("-i", "--input", required=True, help=".llz packet (or model using --model-info)")
    inspect.add_argument("--model", help="the corresponding .llmodel")
    inspect.add_argument("--model-info", action="store_true", help="inspect an .llmodel instead")

    demo = sub.add_parser("demo", help="run an in-memory round-trip using the starter model")
    demo.add_argument("--text", default="These cats run.\nThis dog runs. 🐈")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        if args.command == "train":
            cfg = TrainingConfig(min_rule_support=args.min_rule_support,
                min_rule_agreement=args.min_rule_agreement,
                min_direction_dominance=args.min_direction_dominance,
                min_pos_count=args.min_pos_count,
                min_number_count=args.min_number_count)
            model = LangLetModel.train_from_conllu(args.conllu, config=cfg)
            model.save(args.output)
            print(_plain_json({"saved": args.output, "sentences": model.training_sentences,
                               "tokens": model.training_tokens, "rules": len(model.rules),
                               "fingerprint": model.fingerprint}))
            return 0
        if args.command == "starter":
            model = LangLetModel.starter()
            model.save(args.output)
            print(_plain_json({"saved": args.output, "rules": len(model.rules),
                               "fingerprint": model.fingerprint}))
            return 0
        if args.command == "encode":
            if args.input is not None:
                # Read bytes explicitly: universal-newline mode would alter CRLF.
                text = Path(args.input).read_bytes().decode("utf-8", errors="strict")
            else:
                text = args.text
            codec = LangLet(_load_model(args.model))
            packet = codec.encode(text)
            packet.save(args.output, compress=not args.no_compress)
            print(_plain_json({"saved": args.output, "tokens": packet.token_count,
                               "model_id": packet.model_id}))
            return 0
        if args.command == "decode":
            packet = Packet.load(args.input)
            decoded = LangLet(_load_model(args.model)).decode_text(packet)
            data = decoded.encode("utf-8")
            if args.output:
                Path(args.output).write_bytes(data)
                print(_plain_json({"saved": args.output, "bytes": len(data)}))
            else:
                sys.stdout.buffer.write(data)
                sys.stdout.buffer.flush()
            return 0
        if args.command == "analyze":
            data = Path(args.input).read_bytes().decode("utf-8") if args.input else args.text
            codec = LangLet(_load_model(args.model))
            print(_plain_json(codec.inspect(codec.encode(data))))
            return 0
        if args.command == "inspect":
            if args.model_info:
                model = LangLetModel.load(args.input)
                data = {"fingerprint": model.fingerprint,
                        "training_sentences": model.training_sentences,
                        "training_tokens": model.training_tokens,
                        "rules": len(model.rules), "pos_symbols": len(model.pos_alphabet),
                        "lexical_fibres": len(model.lexical_groups)}
            else:
                data = LangLet(_load_model(args.model)).inspect(Packet.load(args.input))
            print(_plain_json(data))
            return 0
        if args.command == "demo":
            codec = LangLet()
            packet = codec.encode(args.text)
            reconstructed = codec.decode_text(Packet.from_bytes(packet.to_bytes()))
            if reconstructed != args.text:
                raise LangLetError("demo round-trip failed")
            print(_plain_json({"input": args.text, "reconstructed": reconstructed,
                               "summary": codec.inspect(packet)}))
            return 0
    except (LangLetError, ValueError, UnicodeError, OSError) as exc:
        print(f"langlet: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
