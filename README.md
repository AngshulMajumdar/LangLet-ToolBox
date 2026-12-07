# LangLet

**Lossless grammar-relative multiresolution transforms for linguistic symbols.**

LangLet is a standalone Python toolbox that separates a text's grammatical feature field from its exact lexical identities. A deterministic forest is reconstructed from a transmitted POS stream; orthogonal Haar merges transform the Number feature field. A separate categorical lexical/UTF-8 stream reconstructs the original text.

- Pure Python, CPU-only, no runtime dependencies.
- Reversible Unicode text, punctuation, whitespace, and CRLF line endings.
- Model training from Universal Dependencies CoNLL-U data.
- Exact word and categorical-feature reconstruction with a matching frozen model.
- Python API and command-line interface.

## Install

```bash
python -m pip install .
```

Or install the included universal wheel from `dist/`:

```bash
python -m pip install dist/langlet-0.1.0-py3-none-any.whl
```

Requires Python 3.9 or newer. No GPU or model downloads are needed.

## Quick start

```bash
langlet demo
langlet encode --text "These cats run." -o example.llz
langlet decode -i example.llz -o restored.txt
langlet inspect -i example.llz
langlet analyze --text "These cats run."
```

Without `--model`, LangLet uses a **small bundled starter model**, intended only to demonstrate the API. The model and stream are separate: decoding requires the exact model used for encoding.

### Train your own model

```bash
langlet train train.conllu -o language.llmodel
langlet encode --model language.llmodel -i original.txt -o text.llz
langlet decode --model language.llmodel -i text.llz -o reconstructed.txt
```

For small demonstration corpora, reduce the minimum rule support:

```bash
langlet train examples/starter.conllu -o demo.llmodel --min-rule-support 2
```

### Python API

```python
from langlet import LangLet, LangLetModel, Packet

codec = LangLet()                 # bundled starter model
packet = codec.encode("These cats run.\n")
packet.save("example.llz")

recovered = codec.decode_text(Packet.load("example.llz"))
assert recovered == "These cats run.\n"

print(codec.inspect(packet))     # forest and transform diagnostics

# A reusable trained model:
model = LangLetModel.train_from_conllu(["train.conllu"])
model.save("language.llmodel")
codec = LangLet(LangLetModel.load("language.llmodel"))
```

Explicit token arrays are also supported through `encode_tokens()` and `decode_tokens()`. Unlike `encode()`, these preserve caller-provided token boundaries, rather than recovering a concatenated text string.

## What is stored?

The `.llz` file contains a self-describing, optionally zlib-compressed JSON stream: a categorical POS path, the forest's real-valued Number coarse/detail coefficients, categorical lexical ranks, and escaped UTF-8 literals. `.llmodel` is a separate, frozen JSON vocabulary and grammatical-rule model. The stream carries the model's SHA-256 fingerprint to prevent accidental mismatches.

**This is a reversible transform toolbox, not a claimed entropy coder.** The numerical coefficient stream is not guaranteed to be smaller than the original text. With unknown Number labels, zero grammatical detail means equality of encoded labels, not necessarily observed linguistic agreement. The bundled starter is not an accurate dependency parser.

For more information see [Training and custom transports](docs/TRAINING.md) and [Stream format](docs/FORMAT.md).

## Tests

```bash
python -m pip install -e '.[test]'
python -m pytest
```

The repository includes cross-version GitHub Actions CI and produces a pure-Python wheel.

## License

MIT. See [LICENSE](LICENSE).
