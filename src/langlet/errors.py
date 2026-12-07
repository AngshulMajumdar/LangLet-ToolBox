"""Public exceptions."""

class LangLetError(Exception):
    """Base error for LangLet operations."""


class ModelError(LangLetError, ValueError):
    """Invalid or incompatible training model."""


class StreamError(LangLetError, ValueError):
    """Malformed or incompatible encoded stream."""
