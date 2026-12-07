import json
from pathlib import Path
import copy
import pytest
from langlet import LangLet, LangLetModel, Packet, StreamError, ModelError, tokenize


@pytest.mark.parametrize("text", [
    "", "\r\n\t\u00a0\ufeff", "These cats run.\nThis cat runs.",
    "A line\r\nand another\rline\n", "\t   ",
    "H0\u0301i हिन्दी العربية ગુજરાતી 한국어 ",
    "😅🌠𑱣𝄞👩🏽\u200d🔬", "--!?\u0000\u0001word", "Unknown_xyzzy ",
    "The word 𝙻𝚊𝚗𝚐𝙻𝚎𝚝 repeated 𝙻𝚊𝚗𝚐𝙻𝚎𝚝."
])
def test_exact_unicode_text_roundtrip(text, trained):
    codec = LangLet(trained)
    p = codec.encode(text)
    restored = Packet.from_bytes(p.to_bytes())
    assert codec.decode(restored) == text
    assert codec.decode_text(restored).encode("utf-8") == text.encode("utf-8")
    assert codec.inspect(restored)["number_parseval_relative_error"] < 1e-11


def test_byte_identical_utf8_preserves_crlf(tmp_path, trained):
    codec = LangLet(trained)
    raw = "a\r\nb\nc\rd\t\u2028e".encode("utf-8")
    inp = tmp_path / "raw.txt"
    inp.write_bytes(raw)
    p = codec.encode(inp.read_bytes().decode("utf-8"))
    assert codec.decode_text(p).encode("utf-8") == raw


def test_token_mode_retains_explicit_boundaries(trained):
    codec = LangLet(trained)
    words = ["These", "cats", "run", ".", " \r\n", "अ", "ज्ञ", "Z"]
    p = codec.encode_tokens(words)
    assert codec.decode(p) == words
    assert codec.decode_tokens(p) == words
    with pytest.raises(StreamError):
        codec.decode_text(p)


def test_invalid_empty_token_rejected(trained):
    with pytest.raises(ValueError):
        LangLet(trained).encode_tokens([""])


def test_lexical_substitution_preserves_grammatical_stream(trained):
    codec = LangLet(trained)
    a = codec.encode_tokens(["These", "cats", "run"])
    b = codec.encode_tokens(["Those", "cats", "run"])
    assert a.pos == b.pos and a.number == b.number
    assert a.lexical != b.lexical
    assert codec.decode(a) != codec.decode(b)


def test_wrong_model_fingerprint_rejected(trained):
    codec = LangLet(trained)
    pkt = codec.encode("These cats run.")
    modified = trained.with_transports({"det": {"Sing": "Plur", "Plur": "Sing", "UNK": "UNK"}})
    with pytest.raises(StreamError, match="fingerprint"):
        LangLet(modified).decode(pkt)


def test_stream_truncation_and_corruption_detected(trained):
    codec = LangLet(trained)
    packet = codec.encode("👩🏽‍🔬")
    data = packet.to_dict()
    data["streams"]["utf8"] = data["streams"]["utf8"][:-1]
    with pytest.raises(StreamError):
        codec.decode(Packet.from_dict(data))
    p2 = codec.encode("These cats run.").to_dict()
    p2["streams"]["pos"][0] = 3.4
    with pytest.raises(StreamError):
        codec.decode(Packet.from_dict(p2))
    p3 = codec.encode("These cats run.").to_dict()
    p3["streams"]["number"]["detail"][0] = [0.8, 0.4, 0]
    with pytest.raises(StreamError):
        codec.decode(Packet.from_dict(p3))


def test_compressed_and_json_wire_packets(trained):
    codec = LangLet(trained)
    p = codec.encode("These cats run.")
    for compress in (True, False):
        buf = p.to_bytes(compress=compress)
        assert codec.decode_text(Packet.from_bytes(buf)) == "These cats run."
        with pytest.raises(StreamError):
            Packet.from_bytes(buf[:-3])
    with pytest.raises(StreamError):
        Packet.from_bytes(b"not a packet")


def test_packet_file_read_write(tmp_path, trained):
    codec = LangLet(trained)
    p = codec.encode("unknown 😎\n")
    out = tmp_path / "sample.llz"
    p.save(out)
    assert codec.decode_text(Packet.load(out)) == "unknown 😎\n"


def test_starter_from_public_constructor():
    codec = LangLet()
    p = codec.encode("These cats run. New vocabulary 🤖")
    assert codec.decode_text(p) == "These cats run. New vocabulary 🤖"
