import json
from pathlib import Path
from langlet.cli import main


def test_cli_starter_and_text_file_roundtrip(tmp_path):
    model = tmp_path / 'starter.llmodel'
    out = tmp_path / 'encoded.llz'
    original = tmp_path / 'original.txt'
    decoded = tmp_path / 'decoded.txt'
    payload = 'These cats run.\r\nunknown\t💙\n'.encode('utf-8')
    original.write_bytes(payload)
    assert main(['starter', '-o', str(model)]) == 0
    assert main(['encode', '--model', str(model), '-i', str(original), '-o', str(out)]) == 0
    assert main(['inspect', '--model', str(model), '-i', str(out)]) == 0
    assert main(['decode', '--model', str(model), '-i', str(out), '-o', str(decoded)]) == 0
    assert decoded.read_bytes() == payload


def test_cli_train_from_example(tmp_path):
    src = Path(__file__).resolve().parents[1] / 'examples/starter.conllu'
    dst = tmp_path / 'trained.llmodel'
    assert main(['train', str(src), '-o', str(dst), '--min-rule-support', '2']) == 0
    assert dst.exists()
    assert main(['inspect', '-i', str(dst), '--model-info']) == 0


def test_cli_demo():
    assert main(['demo', '--text', 'These cats run.\r\n']) == 0
    assert main(['analyze', '--text', 'These cats run.']) == 0
