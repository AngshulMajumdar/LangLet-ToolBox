# Training and grammatical transports

LangLet learns a frozen vocabulary, majority POS/Number features, and a small set of directional dependency templates from annotated CoNLL-U files. It does not require a neural parser or a GPU.

## CoNLL-U data

`langlet train` accepts one or several files. The reader uses `FORM`, `UPOS`, `FEATS`, `HEAD`, and `DEPREL`; it skips CoNLL-U multiword ranges and decimal empty nodes. `FEATS` may contain `Number=Sing` or `Number=Plur`. All other Number forms, missing annotations, and unseen words are assigned the encoded `UNK` feature.

Default selection parameters:

| Parameter | Value |
|---|---:|
| POS minimum frequency | 2 |
| POS majority fraction | 0.80 |
| Number minimum observed frequency | 2 |
| Number majority fraction | 0.90 |
| Dependency-template minimum known-Number support | 100 |
| Dependency-template Number-agreement fraction | 0.90 |
| Dominant head-direction fraction | 0.66 |
| Maximum head–dependent token distance | 5 |
| Distance penalty | 1.25 per token |

The executed relation inventory is `amod`, `nsubj`, `det`, `aux`, `cop`. The label-to-POS and label-to-Number lookups use case-folded words. Lexical ranks retain **exact original case and Unicode form**. Every lexical group includes an implicit escape rank for unseen strings, with terminated literal UTF-8 bytes.

The forest selects candidates by `log1p(template_support) * agreement - 1.25 * distance`, descending, allowing at most one head per dependent and no cycles. Ties, group ordering, and postorder traversal are deterministic. The decoder builds the identical forest from the already decoded POS symbols and the shared model; it never needs the original words, test annotations, or serialized forest edges.

## Custom transports

The default Number-feature transport is the identity. The Python API supports orthogonal permutations of `Sing` and `Plur` that preserve the missing-value symbol `UNK`:

```python
from langlet import LangLetModel, LangLet

model = LangLetModel.load("language.llmodel")
flipped = model.with_transports({
    "nsubj": {"Sing": "Plur", "Plur": "Sing", "UNK": "UNK"}
})
flipped.save("custom.llmodel")
codec = LangLet(flipped)
```

The transport maps the grammatical feature index **from the predicted head frame into the predicted dependent frame**. The implementation applies its transpose during analysis and the forward permutation during synthesis. The forest's postorder rooted orientation is handled automatically. Nonidentity transports are a mathematical extension and must be selected for a linguistically meaningful use case; arbitrary permutations are not evidence of grammatical validity.

## Model compatibility

The `.llmodel` file is shared frozen state. Even a model differing only in its transport mapping has a different fingerprint; the decoder will reject a packet encoded with another model. Store and version the model alongside any distributed encoded text.

POS, Number, and lexical categories are not inferred from undecoded word forms at decoding time: they are reconstructed from the transmitted streams. The model's lookup tables are used by the **encoder** to factor the input words and by the **decoder** to validate restored forms.
