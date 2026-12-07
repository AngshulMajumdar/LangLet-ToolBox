from pathlib import Path
import pytest
from langlet import LangLetModel, TrainingConfig

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "starter.conllu"


@pytest.fixture(scope="session")
def trained():
    return LangLetModel.train_from_conllu([EXAMPLES], config=TrainingConfig(min_rule_support=2))
