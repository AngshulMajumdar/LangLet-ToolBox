"""LangLet: lossless grammar-relative wavelets for linguistic symbols.

The package runs entirely on the CPU and needs only the Python standard library.
"""

from .codec import LangLet, Packet, tokenize
from .conllu import Sentence, Token, iter_conllu, parse_conllu_lines
from .forest import Edge, Forest, Merge, build_forest
from .model import LangLetModel, Rule, TrainingConfig
from .wavelets import (Coefficients, analyze, analyze_vectors, synthesize,
                       synthesize_vectors, parseval_error)
from .errors import LangLetError, ModelError, StreamError

__all__ = (
    "LangLet", "Packet", "tokenize", "LangLetModel", "TrainingConfig", "Rule",
    "Sentence", "Token", "iter_conllu", "parse_conllu_lines",
    "Edge", "Forest", "Merge", "build_forest", "Coefficients", "analyze", "analyze_vectors",
    "synthesize", "synthesize_vectors", "parseval_error", "LangLetError", "ModelError", "StreamError",
)
__version__ = "0.1.0"
