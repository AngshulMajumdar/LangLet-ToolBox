# Inside LangLet: Vanishing Details Without Losing the Words

*Why grammar-relative detail energy can disappear across distinct words.*

There are two distinct notions of difference in a text sequence. One asks whether the **words are the same**. Another asks whether they share a **particular grammatical feature**. Signal processing can measure either one, but the signals are different.

LangLet builds a reversible categorical factorization to keep those notions separate. Every input word is assigned trained POS and Number labels, together with a residual lexical identity. The Number label is represented numerically by one of three indicator vectors: singular, plural or unknown.

## A weighted merge

Suppose two forest subtrees contain `n_h` and `n_m` leaf positions. Their current coarse feature vectors are `h` and `m`. With

    alpha = sqrt(n_h / (n_h + n_m))
    beta  = sqrt(n_m / (n_h + n_m))

the identity-transport Haar merge is

    s =  alpha*h + beta*m
    d = -beta*h  + alpha*m

and the inverse is

    h = alpha*s - beta*d
    m = beta*s  + alpha*d

The sum and difference are taken over **feature indicators**, not over words. Version 1 also supports mathematically admissible permutation transports; the default system uses identity transport.

## What a zero coefficient means

If all leaves of a connected forest component have the same indicator after any transport into a common frame, then every detail in that component is zero. The converse also holds: when all component details vanish, the original indicator field is constant in that frame.

A single zero detail is weaker. If two subtrees have the same *mean* indicator vector, their parent detail can vanish even when each subtree contains mixed features. The complete component theorem must not be mistaken for a claim about one coefficient.

The label `UNK` deserves special attention. Two unknown labels may cancel, but that says only that the **encoded field** agrees. It does not reveal an unobserved grammatical truth.

## The energy of a single feature change

For an initially constant component of `k` tokens, changing one indicator from one category to another yields

    detail energy = 2 * (1 - 1/k)

while the squared coarse change is `2/k`. The details that can change lie on the edited token's merge ancestry path; off-path details remain unchanged.

This is a deterministic statement about an orthogonal linear transform under a fixed topology. It is not a claim that LangLet automatically finds or fixes grammar errors.

## Why the words are still recoverable

The orthogonal Number channel is only one part of the representation. The decoder first recovers POS, reconstructs the same deterministic forest, then uses inverse weighted Haar merges to recover Number. Known lexical ranks or escaped UTF-8 literals reconstruct surface tokens exactly. The original text mode also records punctuation and whitespace.

The full representation is therefore lossless while the grammatical subrepresentation remains invariant under substitutions that preserve POS and Number.

## The scientific distinction

Symbolic transforms and numerical tree/graph wavelets existed before LangLet. The contribution is their integration into a specific grammar-relative, decoder-synchronous **symbolic signal representation** with explicit reconstruction and cancellation properties—not a claim that Haar arithmetic has changed.

**Toolbox:** https://github.com/AngshulMajumdar/LangLet-ToolBox  
**Documentation:** https://angshulmajumdar.github.io/LangLet-ToolBox/
