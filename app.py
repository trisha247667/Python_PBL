"""Web demo: type a message, see whether the model thinks it is spam, and why.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

On start-up the app rebuilds the model Phase 3 selected (from
results/best_model_config.json), trains it on the same training split, and
measures it on the same test split. Training takes about a second, and it
means no pickled model file has to be stored in the repository.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for sub in ["", "Phase_2_Data_Preprocessing", "Phase_3_Model_Training"]:
    sys.path.insert(0, str(ROOT / sub))

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

import common
from plot_style import COLORS
from phase2_preprocessing import prepare, split
from phase3_training import pipeline_from_config

BORDERLINE = 0.25   # |score| below this is reported as uncertain
REPO_URL = "https://github.com/trisha247667/Python_PBL"

EXAMPLES = {
    "Prize spam": "WINNER!! You have been selected to receive a £900 prize reward! "
                  "To claim call 09061701461. Valid 12 hours only.",
    "Normal chat": "Hey, are we still meeting at the library at 5? I'll bring the notes.",
    "Tricky: OTP": "Your OTP for login is 482113. Do not share it with anyone.",
    "Phishing": "URGENT: your bank account is suspended. Verify now at secure-bank-login.net",
}


@st.cache_resource(show_spinner="Training the model (first load only)...")
def load_model():
    config = json.loads(common.BEST_CONFIG.read_text())
    df, _ = prepare(pd.read_csv(common.RAW_DATA))
    train, test = split(df)
    pipe = pipeline_from_config(config).fit(train["message"], train["label"])

    pred = pipe.predict(test["message"])
    y = test["label"]
    cm = confusion_matrix(y, pred, labels=["ham", "spam"])
    metrics = {
        "f1": f1_score(y, pred, pos_label="spam"),
        "precision": precision_score(y, pred, pos_label="spam"),
        "recall": recall_score(y, pred, pos_label="spam"),
        "ham_blocked": int(cm[0, 1]), "n_ham": int(cm[0].sum()),
        "spam_missed": int(cm[1, 0]), "n_spam": int(cm[1].sum()),
        "n_train": len(train), "n_test": len(test),
    }
    return pipe, config, metrics


def explain(pipe, text: str, k: int = 6):
    """Which words in this message pushed the decision, and how much.

    For a linear model the score is a sum of (word weight x word's TF-IDF
    value) plus a constant, so each word's share can be read off directly.
    """
    vec, clf = pipe[0], pipe[-1]
    if not hasattr(clf, "coef_"):
        return None, None
    x = vec.transform([text])
    coef = np.asarray(clf.coef_).ravel()
    if list(clf.classes_)[1] != "spam":
        coef = -coef
    idx = x.indices
    contrib = x.data * coef[idx]
    words = vec.get_feature_names_out()[idx]
    table = pd.DataFrame({"word or phrase": words, "push": contrib})
    spam = table[table["push"] > 0].nlargest(k, "push")
    ham = table[table["push"] < 0].nsmallest(k, "push").assign(push=lambda d: -d["push"])
    return spam, ham


# ---------------------------------------------------------------- page ----
st.set_page_config(page_title="SMS Spam Detector", page_icon="📩", layout="centered")
pipe, config, m = load_model()

with st.sidebar:
    st.header("About the model")
    st.markdown(
        f"**{config['model']}** on TF-IDF features, chosen by 5-fold cross-validation "
        f"from Naive Bayes, Logistic Regression and Linear SVM.\n\n"
        f"Trained on {m['n_train']:,} messages, tested on {m['n_test']:,} it never saw:")
    c1, c2 = st.columns(2)
    c1.metric("F1 (spam)", f"{m['f1']:.3f}")
    c2.metric("Spam caught", f"{m['recall']:.1%}")
    c1.metric("Precision", f"{m['precision']:.1%}")
    c2.metric("Real msgs blocked", f"{m['ham_blocked']} / {m['n_ham']}")
    st.markdown(
        "**Limitations:** the training data is English SMS from 2011, mostly UK and "
        "Singapore. Modern phishing, OTPs, Indian SMS formats and Hinglish are not "
        "well represented, so treat results on those with caution.")
    st.markdown(f"[Code, data and full evaluation on GitHub]({REPO_URL})")

st.title("📩 SMS Spam Detector")
st.caption("Type or paste a text message. The model says whether it looks like spam "
           "and shows which words drove that decision.")

if "text" not in st.session_state:
    st.session_state.text = ""

st.write("Try an example:")
cols = st.columns(len(EXAMPLES))
for col, (label, msg) in zip(cols, EXAMPLES.items()):
    if col.button(label, width="stretch"):
        st.session_state.text = msg

text = st.text_area("Message", key="text", height=110,
                    placeholder="e.g. Congratulations! You've won a free cruise. Call now...")

if text.strip():
    label = pipe.predict([text])[0]
    score = float(common.spam_score(pipe, [text])[0])

    if label == "spam":
        st.error(f"### 🚫 Spam\nScore **{score:+.3f}**")
    else:
        st.success(f"### ✅ Not spam (ham)\nScore **{score:+.3f}**")
    if abs(score) < BORDERLINE:
        st.warning("**Borderline:** this message is very close to the decision boundary, "
                   "so the model is unsure. A small change in wording could flip the result.")
    st.caption("The score is the model's distance from its decision boundary: above 0 means "
               "spam, below 0 means not spam, and the further from 0 the more confident it is. "
               "It is not a probability.")

    spam_words, ham_words = explain(pipe, text)
    if spam_words is not None:
        st.subheader("Why?")
        left, right = st.columns(2)
        biggest = max([t["push"].max() for t in (spam_words, ham_words) if not t.empty] or [1.0])
        for col, title, table, color in [
                (left, "Pushes towards **spam**", spam_words, COLORS["spam"]),
                (right, "Pushes towards **not spam**", ham_words, COLORS["ham"])]:
            col.markdown(title)
            if table.empty:
                col.caption("Nothing in this message.")
            else:
                col.dataframe(
                    table, hide_index=True, width="stretch",
                    column_config={"push": st.column_config.ProgressColumn(
                        "strength", format="%.2f", min_value=0,
                        max_value=float(biggest), color=color)})
        st.caption("Words the model never saw in training are ignored.")

    with st.expander("What the model actually reads"):
        cleaned = config["params"].get("tfidf__preprocessor", "clean_normalized")
        st.code(getattr(common, cleaned)(text), language=None)
        st.caption("Before scoring, text is lowercased and phone numbers, money amounts, "
                   "URLs, emails and other numbers become placeholder words such as "
                   "phonetoken. Thousands of spam messages share these placeholders, "
                   "while each actual number is different.")
else:
    st.info("Enter a message above, or click one of the examples.")
