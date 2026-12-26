"""Quick checks that catch the mistakes this project used to have.

    python -m pytest -q
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Phase_2_Data_Preprocessing"))

import common  # noqa: E402
from phase2_preprocessing import prepare, split  # noqa: E402


def test_clean_basic_matches_original_behaviour():
    assert common.clean_basic("Hello, WORLD!!") == "hello world"


@pytest.mark.parametrize("text, token", [
    ("Call 09061701461 now", "phonetoken"),
    ("Visit www.win-big.com today", "urltoken"),
    ("You won £500 cash", "moneytoken"),
    ("Only 150p per msg", "moneytoken"),
    ("mail me at a.b@example.com", "emailtoken"),
    ("See you at 8", "numtoken"),
])
def test_clean_normalized_replaces_spam_signals(text, token):
    assert token in common.clean_normalized(text).split()


def test_dataset_placeholder_is_not_a_feature():
    cleaned = common.clean_normalized("I am  &lt;#&gt;  minutes away")
    assert "ltgt" not in cleaned and "numtoken" in cleaned.split()


def test_prepare_removes_duplicates_and_conflicts():
    df = pd.DataFrame({
        "label": ["ham", "ham", "spam", "ham", "spam", " SPAM "],
        "message": ["hi", "hi", "win now", "same", "same", "free prize"],
    })
    out, stats = prepare(df)
    assert out["message"].is_unique
    assert "same" not in set(out["message"])          # conflicting label dropped
    assert set(out["label"]) <= {"ham", "spam"}
    assert stats["conflicting_messages_removed"] == 1


def test_split_has_no_overlap_and_keeps_class_ratio():
    df, _ = prepare(pd.read_csv(common.RAW_DATA))
    train, test = split(df)
    assert not set(train["message"]) & set(test["message"])
    ratio = lambda d: (d["label"] == "spam").mean()
    assert abs(ratio(train) - ratio(test)) < 0.01


@pytest.mark.skipif(not common.BEST_MODEL.exists(), reason="run run_all.py first")
def test_saved_model_classifies_raw_text():
    import joblib
    pipe = joblib.load(common.BEST_MODEL)["pipeline"]
    preds = pipe.predict(["WINNER!! Claim your £1000 prize, call 09061701461 now",
                          "are we still meeting for lunch tomorrow?"])
    assert list(preds) == ["spam", "ham"]
