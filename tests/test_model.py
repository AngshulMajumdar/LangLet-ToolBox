import json
from pathlib import Path
import pytest
from langlet import LangLetModel, TrainingConfig, ModelError


def test_model_serialize_identical(tmp_path, trained):
    path = tmp_path / "model.llmodel"
    trained.save(path)
    copy = LangLetModel.load(path)
    assert copy.fingerprint == trained.fingerprint
    assert copy.to_dict() == trained.to_dict()
    assert copy.pos_alphabet[-1].startswith("\0")
    assert len(copy.rules) == 2
    assert copy.features("These") == ("DET", "Plur")
    assert copy.features("THIS") == ("DET", "Sing")
    assert copy.features("undocumented_words_0") == ("UNK", "UNK")


def test_model_training_is_order_independent_for_consistent_data(trained):
    assert trained.features("those") == ("DET", "Plur")
    assert trained.features("cats") == ("NOUN", "Plur")
    assert trained.features("run") == ("VERB", "Plur")
    assert trained.features("runs") == ("VERB", "Sing")
    assert trained.features(".") == ("PUNCT", "UNK")


def test_invalid_transport_unk_fails(trained):
    with pytest.raises(ModelError):
        trained.with_transports({"nsubj": {"Sing": "Plur", "Plur": "UNK", "UNK": "Sing"}})


def test_nonidentity_transport_is_exact_valid_permutation(trained):
    model = trained.with_transports({"nsubj": {"Sing": "Plur", "Plur": "Sing", "UNK": "UNK"}})
    assert model.transport("nsubj") == (1, 0, 2)
    assert model.fingerprint != trained.fingerprint


def test_starter_model_matches_fixture(trained):
    shipped = LangLetModel.starter()
    assert shipped.fingerprint == trained.fingerprint


def test_corpus_configuration_validation():
    with pytest.raises(ValueError):
        TrainingConfig(min_rule_support=0)
    with pytest.raises(ValueError):
        TrainingConfig(number_confidence=5)
