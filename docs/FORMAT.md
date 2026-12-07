# LangLet model and packet format, version 1

LangLet is an exact symbolic reconstruction system with a real-valued, critically sampled grammatical channel. It does not assert that its entire four-stream representation is globally orthogonal or entropy-minimal.

## Model: `.llmodel`

A UTF-8 JSON object with format identifier `langlet.model` and version `1`. Fields include training thresholds, case-folded POS/Number maps, sorted lexical groups, directional rule templates, optional orthogonal feature transports, and training metadata. The canonical SHA-256 hash (sorted compact JSON, UTF-8) identifies the complete model, including its rule and transport parameters.

There is no network access at runtime. Models can be trained locally and are portable between Python installations.

## Encoded packet: `.llz`

Header bytes:

- `LLT1Z`: zlib-compressed UTF-8 JSON.
- `LLT1J`: uncompressed UTF-8 JSON.

The JSON format identifier is `langlet.stream`, version `1`, and includes the model fingerprint, token count, text/token mode, tokenizer identifier, and the streams:

- `pos`: a terminated concatenation of balanced, uniform categorical-Haar paths, one per POS symbol plus EOS;
- `number`: `coarse` vector per grammatical forest root and `detail` vector per merge, both in deterministic postorder;
- `lexical`: a concatenation of categorical-Haar paths over frozen ordered (POS, Number) word groups, followed by an implicit escape leaf;
- `utf8`: literal bytes for escape leaves, each terminated by the special categorical symbol 256 in the alphabet of size 257.

A balanced categorical path starts with scaling coefficient `1/sqrt(M)`, where `M` is alphabet size. Each subsequent signed coefficient selects the next binary partition branch. The decoder checks scaling and branch magnitudes, so corrupted or truncated paths are rejected. In the singleton-alphabet case, only scaling is transmitted.

The forest structure itself is **not transmitted**. The decoder reproduces it deterministically using decoded POS labels and the frozen rules. Orthogonal inverse synthesis restores Number indicators, and within-(POS, Number) lexical ranks plus escapes restore word identities.

## Text tokenization

In `text` mode, input text is split into maximal runs of Unicode `\w`, maximal runs of Unicode whitespace `\s`, and individual remaining characters, using Python's Unicode-aware regular expressions. Whitespace is retained **as literal input symbols**; original line endings and punctuation are not inferred. The token sequence concatenates to the identical input string.

Only well-formed UTF-8 byte strings can be written to a `.llz` text stream. Arbitrary non-UTF-8 binary files are not an intended input. In `tokens` mode, the caller provides token boundaries explicitly; the decode API returns the same array of strings.

## Numerical precision and constraints

Finite IEEE-754 double-precision values are stored as decimal JSON numbers. The inverse checks reconstructed vectors against canonical categorical indicators within a small floating tolerance. The orthogonal transform is mathematically exact over real arithmetic; floating computations incur rounding at approximately machine precision. This serialization is **not** quantized to fixed-width integers or entropy-coded bitstreams.

A compressed packet is decompressed subject to a 256 MiB decoded-size limit; escaped literals are capped at 16 MiB per token. The decoder rejects incompatible model fingerprints, incomplete paths, malformed UTF-8, invalid categorical magnitudes, inconsistent features, and unexpected trailing data.

Version 1 supports `Sing`, `Plur`, and `UNK` in the Number channel. Transport permutations must fix `UNK`.
