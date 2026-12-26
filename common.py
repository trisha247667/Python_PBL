"""Shared paths, settings and text-cleaning functions used by every phase.

Keeping these in one place means every phase cleans text the same way, and a
saved model can always find the cleaning function it was trained with.
"""
import html
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ---- Data -----------------------------------------------------------------
PHASE1_DIR = ROOT / "Phase_1_Data_Collection"
RAW_DATA = PHASE1_DIR / "sms_spam_collection.csv"        # UCI SMS Spam Collection
SYNTHETIC_DATA = PHASE1_DIR / "spam_dataset_1000.csv"    # original small file (kept for comparison)

# ---- Generated files -------------------------------------------------------
OUTPUTS = ROOT / "outputs"      # intermediate files + trained models (not committed)
RESULTS = ROOT / "results"      # metrics and figures (committed, so reviewers can see them)
TRAIN_CSV = OUTPUTS / "train.csv"
TEST_CSV = OUTPUTS / "test.csv"
MODELS_DIR = OUTPUTS / "models"
BEST_MODEL = MODELS_DIR / "best_model.joblib"
BEST_CONFIG = RESULTS / "best_model_config.json"   # selected model + settings (used by app.py)

# ---- Experiment settings ---------------------------------------------------
RANDOM_STATE = 42     # fixed seed so every run gives the same split and results
TEST_SIZE = 0.20      # 20% of unique messages are held out and only used in Phase 4
CV_FOLDS = 5
POS_LABEL = "spam"    # the class we care about catching

# ---- Text cleaning ---------------------------------------------------------
_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def clean_basic(text) -> str:
    """The original project's cleaning: lowercase and strip punctuation."""
    return str(text).lower().translate(_PUNCT_TABLE)


_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b\S+\.(?:com|net|org|co\.uk|biz|info)\S*)")
_EMAIL_RE = re.compile(r"\b\S+@\S+\.\S+\b")
_PHONE_RE = re.compile(r"\b\d{5,}\b")            # long digit strings, e.g. 09061701461
_MONEY_RE = re.compile(r"[£$€]\s?\d+[\d,.]*|\d+[\d,.]*\s?(?:p|pence|gbp|usd)\b")
_NUM_RE = re.compile(r"\b\d+\b")


def clean_normalized(text) -> str:
    """Lowercase, then replace URLs, emails, phone numbers, amounts of money and
    other numbers with placeholder words before stripping punctuation. Also
    undoes HTML escaping (see below).

    Why: stripping punctuation destroys strong spam signals ("£500",
    "www.win.com", "09061701461"). Each of these is unique, so the model can't
    learn from it, but the placeholder words (urltoken, phonetoken, ...) are
    shared by thousands of spam messages. Phase 3 compares this with
    clean_basic using cross-validation instead of assuming it helps.
    """
    # The dataset's creators replaced some numbers in ham messages with an
    # HTML-escaped placeholder "&lt;#&gt;" (309 ham, 0 spam). Left alone, the
    # model learns "contains ltgt -> ham", which never happens in real messages.
    t = html.unescape(str(text)).lower().replace("<#>", " 0 ")
    t = _EMAIL_RE.sub(" emailtoken ", t)   # before URLs, or "a@b.com" becomes a URL
    t = _URL_RE.sub(" urltoken ", t)
    t = _MONEY_RE.sub(" moneytoken ", t)
    t = _PHONE_RE.sub(" phonetoken ", t)
    t = _NUM_RE.sub(" numtoken ", t)
    t = t.translate(_PUNCT_TABLE)
    return re.sub(r"\s+", " ", t).strip()


CLEANERS = {"basic": clean_basic, "normalized": clean_normalized}


def spam_score(pipeline, texts):
    """A number per message where higher means 'more likely spam'.

    Uses predict_proba when the model has it (Naive Bayes, Logistic
    Regression) and the SVM's signed distance from its boundary otherwise.
    """
    clf = pipeline[-1]
    classes = list(clf.classes_)
    if hasattr(pipeline, "predict_proba") and hasattr(clf, "predict_proba"):
        return pipeline.predict_proba(texts)[:, classes.index(POS_LABEL)]
    score = pipeline.decision_function(texts)
    return score if classes[1] == POS_LABEL else -score
