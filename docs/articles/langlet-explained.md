# A Wavelet for Words? What LangLet Actually Does

*How to take multiresolution analysis from numerical arrays to linguistic symbols without sacrificing exact reconstruction.*

Signal processing has a beautiful trick. Take a complex signal, separate what is common from what changes, and organize the changes across scales. Wavelets do this for numbers. But text is not a numerical time series. You cannot subtract *books* from *these* and expect an arithmetic result.

LangLet approaches the problem from the other direction: **do not force words to become numbers; explicitly decide which property of the words a numerical transform should measure**.

## Different words, shared grammar

Consider *these books*. The words have different lexical identities, but both can carry a plural Number label. A transform operating on one-hot word identity would see two different symbols. A transform operating on grammatical Number indicators sees equality, so its difference coefficient can vanish.

That observation by itself is not new numerical mathematics. It becomes useful when paired with a **reversible symbolic representation**: LangLet stores a coarse part-of-speech label, a grammatical Number label, and the residual information needed to recover the exact surface word.

The residual may be a rank in a learned lexical group. For an unseen word it can be a literal UTF-8 escape. The grammatical representation can disregard spelling differences without deleting them from the complete code.

## The forest belongs to the signal, not to a parser at decode time

A conventional tree-based wavelet needs a tree. LangLet constructs a deterministic forest from a previously transmitted POS sequence and frozen grammar-rule templates learned from Universal Dependencies data.

Why transmit POS first? Because the decoder must arrive at the same graph without requiring the original words or gold dependency annotations. Encoding rules and tie-breaks are fixed; the forest is reproducible from what has already been decoded.

The current implementation uses deliberately simple, conservative rules. Many tokens can remain disconnected. That limits grammatical coverage, but it does not invalidate reconstruction: an isolated node carries a coarse feature vector and no detail coefficient.

## Orthogonal Haar, with a linguistic meaning

Each Number label—singular, plural or unknown—is represented by a three-dimensional canonical indicator. At each forest merge, the transform computes a weighted coarse sum and a signed detail difference. Subtree sizes determine the weights.

The familiar orthogonal properties remain: the Number channel conserves squared energy, has exactly one output feature vector per input position, and admits an exact-arithmetic inverse.

The new interpretive layer is a **grammar-relative vanishing condition**: all details within a connected component are zero exactly when its transported categorical feature indicators are constant. Distinct words can therefore have the same grammatical coefficients.

There is an important caveat: an unknown feature is a real category in the encoded stream. Equality of two unknown labels is not evidence that their true grammar agrees.

## Exact reconstruction is not a compression claim

After inverse synthesis, the decoder recovers Number labels and then uses lexical ranks and escapes to recover original symbols. In text mode, punctuation and Unicode whitespace are preserved as data rather than inferred.

That gives a powerful separation: **one channel expresses a selected linguistic regularity; another retains identity**. It does not mean the resulting files are smaller than text. The optional zlib layer is a storage convenience, not a claim that the transform is a superior entropy coder.

## Where this leads

LangLet offers a concrete research tool for asking where categorical linguistic structure is constant, where local changes appear in a multiresolution representation, and how these properties interact with lossless encoding.

The implementation is CPU-only, pure Python and built as a standalone toolbox. It can be explored using the bundled starter model, or retrained on representative CoNLL-U files. The default Number inventory is narrow, and the framework should not be confused with a full grammatical parser.

**Explore the source:** https://github.com/AngshulMajumdar/LangLet-ToolBox  
**Documentation:** https://angshulmajumdar.github.io/LangLet-ToolBox/
