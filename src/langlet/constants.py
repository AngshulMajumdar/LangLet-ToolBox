"""Shared format constants. The order of FEATURE_LABELS is part of the format."""

FEATURE_LABELS = ("Sing", "Plur", "UNK")
FEATURE_INDEX = {name: i for i, name in enumerate(FEATURE_LABELS)}
UNKNOWN = "UNK"
POS_TERMINATOR = "\x00__LANGLET_POS_END__\x00"
MODEL_FORMAT = "langlet.model"
STREAM_FORMAT = "langlet.stream"
MODEL_VERSION = 1
STREAM_VERSION = 1
MAGIC_COMPRESSED = b"LLT1Z"
MAGIC_JSON = b"LLT1J"
BYTE_END = 256
