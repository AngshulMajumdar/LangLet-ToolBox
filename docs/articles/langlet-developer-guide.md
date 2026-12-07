# Using LangLet in Python: From Unicode to Grammar-Relative Coefficients

*An executable, CPU-only workflow for developers and researchers.*

A research toolbox is useful when you can follow the entire pipeline without adapting a paper-specific experiment. LangLet is designed for this: Python 3.9+, standard-library-only runtime, and a small demonstration model bundled with the package.

## Installation

```bash
git clone https://github.com/AngshulMajumdar/LangLet-ToolBox.git
cd LangLet-ToolBox
python -m pip install .
langlet demo
```

The demo runs a Unicode round-trip entirely in memory. The included starter model exists for convenience; do not interpret its edges as a production dependency parse.

## Encode, inspect, decode

```python
from langlet import LangLet, Packet

codec = LangLet()
text = "These cats run.\r\nThis cat runs."
packet = codec.encode(text)
packet.save("example.llz")

restored = codec.decode_text(Packet.load("example.llz"))
assert restored == text
print(codec.inspect(packet))
```

The `inspect()` output includes the number of tokens, inferred forest edges, connected components, known Number labels, a relative Parseval error and detail energy grouped by merge size.

## Exact text versus token arrays

`encode(text)` retains the original Unicode punctuation and spacing by a reversible tokenizer. If you already have meaningful token boundaries, use `encode_tokens()` and recover the same array through `decode_tokens()`.

```python
packet = codec.encode_tokens(["These", "cats", "run", "."])
assert codec.decode_tokens(packet) == ["These", "cats", "run", "."]
```

A token-array packet is not interchangeable with a text-mode packet: it does not reconstruct unprovided inter-token separators.

## Train a frozen model

```bash
langlet train examples/starter.conllu \
  -o custom.llmodel --min-rule-support 2
langlet encode --model custom.llmodel -i input.txt -o input.llz
langlet decode --model custom.llmodel -i input.llz -o restored.txt
```

The lower threshold is appropriate only for a demonstration corpus. The actual training method collects POS and Number majorities and dependency templates from CoNLL-U, with configurable support and confidence requirements.

The encoded file contains the model's SHA-256 fingerprint. Keep the exact `.llmodel` with the `.llz`; even changing only a transport mapping will make an incompatible fingerprint.

## Explore the lower-level transform

```python
from langlet import LangLetModel, build_forest, analyze, synthesize

model = LangLetModel.starter()
forest = build_forest(["DET", "NOUN", "VERB"], model)
coeffs = analyze(["Plur", "Plur", "Plur"], forest)
assert synthesize(coeffs, forest) == ["Plur", "Plur", "Plur"]
```

The Number channel is orthogonal, but the overall encoded representation also contains POS paths and lexical identity. File sizes may increase. And zero coefficients involving unknown features should not be mistaken for proof of grammatical correctness.

## Next steps

Read the complete API, model and format docs and run the test suite:

```bash
python -m pip install -e '.[test]'
python -m pytest
```

**Source:** https://github.com/AngshulMajumdar/LangLet-ToolBox  
**Documentation:** https://angshulmajumdar.github.io/LangLet-ToolBox/
