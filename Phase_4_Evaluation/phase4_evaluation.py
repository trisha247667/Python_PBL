"""Phase 4 - Evaluation on the held-out test set, error analysis, and a leakage check.

This is the only phase that uses outputs/test.csv. It produces:

  results/phase4_test_results.md      all metrics and tables in one report
  results/test_metrics.csv            per-model test metrics with 95% bootstrap CIs
  results/confusion_matrix.png        confusion matrix of the selected model
  results/precision_recall.png        precision-recall curves for every model
  results/top_features.png            words that push Logistic Regression towards spam / ham
  results/misclassified.csv           every test message the selected model got wrong
  results/leakage_check.csv           why the original 100% accuracy was not real

Run from the repository root:

    python Phase_4_Evaluation/phase4_evaluation.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score)
from sklearn.model_selection import GroupShuffleSplit, train_test_split

import common
from plot_style import COLORS, SERIES, apply_style

MODEL_FILES = {
    "Baseline (always ham)": "baseline_always_ham.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Logistic Regression": "logistic_regression.joblib",
    "Linear SVM": "linear_svm.joblib",
}

# Hand-written messages that are NOT from the dataset. They are a sanity check
# of behaviour on different-looking text, not a measurement.
NEW_EXAMPLES = [
    ("ham", "Can we reschedule the lab viva to Monday?"),
    ("ham", "Mom, I'll be late, the bus is stuck in traffic"),
    ("ham", "Your OTP for login is 482113. Do not share it with anyone."),
    ("ham", "Congratulations! Your internship offer letter is attached, please sign by Friday."),
    ("spam", "Click here to claim your free iPhone now!!! www.free-prizes.biz"),
    ("spam", "URGENT: your bank account is suspended. Verify at secure-bank-login.net"),
    ("spam", "You have been selected for a £2000 Tesco voucher. Text CLAIM to 80608"),
]


def metrics(y_true, y_pred, score=None) -> dict:
    m = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_spam": precision_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "recall_spam": recall_score(y_true, y_pred, pos_label="spam", zero_division=0),
        "f1_spam": f1_score(y_true, y_pred, pos_label="spam", zero_division=0),
    }
    if score is not None:
        m["avg_precision"] = average_precision_score(y_true == "spam", score)
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    m["ham_blocked (FP)"] = int(cm[0, 1])
    m["spam_missed (FN)"] = int(cm[1, 0])
    return m


def bootstrap_ci(y_true, y_pred, n=1000, seed=common.RANDOM_STATE):
    """95% confidence interval for F1(spam), by resampling the test set."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        scores.append(f1_score(y_true[idx], y_pred[idx], pos_label="spam", zero_division=0))
    return np.percentile(scores, [2.5, 97.5])


def plot_confusion(y_true, y_pred, name, out):
    apply_style()
    cm = confusion_matrix(y_true, y_pred, labels=["ham", "spam"])
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    ax.imshow(cm / cm.sum(axis=1, keepdims=True), cmap="Blues", vmin=0, vmax=1.6)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}\n({cm[i, j] / cm[i].sum():.1%} of row)",
                    ha="center", va="center", color=COLORS["text1"])
    ax.set_xticks([0, 1], ["ham", "spam"])
    ax.set_yticks([0, 1], ["ham", "spam"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{name}: test set confusion matrix", loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_pr_curves(curves, out):
    apply_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for (name, (p, r, ap)), color in zip(curves.items(), SERIES):
        ax.plot(r, p, color=color, label=f"{name} (AP {ap:.3f})")
    ax.set_xlabel("Recall (share of spam caught)")
    ax.set_ylabel("Precision (share of flagged that is spam)")
    ax.set_xlim(0.7, 1.005)
    ax.set_ylim(0.5, 1.01)
    ax.text(0.705, 0.505, "axes zoomed: recall from 0.7, precision from 0.5",
            color=COLORS["text2"], fontsize=8, va="bottom")
    ax.set_title("Precision-recall trade-off on the test set", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 0.06))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_top_features(pipeline, out, k=12):
    apply_style()
    vec, clf = pipeline[0], pipeline[-1]
    words = np.array(vec.get_feature_names_out())
    coef = clf.coef_[0] if list(clf.classes_)[1] == "spam" else -clf.coef_[0]
    order = np.argsort(coef)
    idx = np.r_[order[:k], order[-k:]]
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    colors = [COLORS["ham"] if c < 0 else COLORS["spam"] for c in coef[idx]]
    ax.barh(range(len(idx)), coef[idx], color=colors, height=0.7)
    ax.set_yticks(range(len(idx)), words[idx])
    ax.axvline(0, color=COLORS["text2"], linewidth=0.8)
    ax.set_xlabel("Logistic Regression weight  (← towards ham | towards spam →)")
    ax.set_title(f"The {k} strongest words or phrases for each class", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def leakage_check(template) -> pd.DataFrame:
    """Train the selected model's configuration two ways on two datasets:

    * random split on raw rows (what the original project did): copies of the
      same message can land in both train and test.
    * group split by message text: every copy of a message stays on one side,
      so the test set only has messages the model has never seen.
    """
    rows = []
    for path, name in [(common.SYNTHETIC_DATA, "spam_dataset_1000.csv (original)"),
                       (common.RAW_DATA, "UCI SMS Spam Collection")]:
        df = pd.read_csv(path)
        X, y = df["message"], df["label"]
        for method in ["random split (duplicates leak)", "group split (unseen messages only)"]:
            accs, f1s, overlaps = [], [], []
            for seed in range(10):
                if method.startswith("random"):
                    tr, te = train_test_split(np.arange(len(df)), test_size=0.2,
                                              random_state=seed, stratify=y)
                else:
                    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    tr, te = next(gss.split(X, y, groups=X))
                    if y.iloc[te].nunique() < 2:
                        continue
                model = clone(template).fit(X.iloc[tr], y.iloc[tr])
                pred = model.predict(X.iloc[te])
                accs.append(accuracy_score(y.iloc[te], pred))
                f1s.append(f1_score(y.iloc[te], pred, pos_label="spam"))
                overlaps.append(X.iloc[te].isin(set(X.iloc[tr])).mean())
            rows.append({"dataset": name, "split": method, "runs": len(accs),
                         "test_rows_also_in_train": f"{np.mean(overlaps):.0%}",
                         "accuracy_mean": np.mean(accs), "accuracy_std": np.std(accs),
                         "f1_spam_mean": np.mean(f1s), "f1_spam_std": np.std(f1s)})
    return pd.DataFrame(rows)


def to_md(df: pd.DataFrame) -> str:
    """Small markdown table writer (avoids needing the 'tabulate' package)."""
    def fmt(v):
        if isinstance(v, float):
            return "–" if np.isnan(v) else f"{v:.3f}"
        return str(v)
    head = "| " + " | ".join(df.columns) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


def main():
    test = pd.read_csv(common.TEST_CSV)
    X, y = test["message"], test["label"].to_numpy()
    best = joblib.load(common.BEST_MODEL)
    best_name, best_pipe = best["name"], best["pipeline"]

    rows, curves, preds = [], {}, {}
    for name, fname in MODEL_FILES.items():
        pipe = joblib.load(common.MODELS_DIR / fname)
        pred = pipe.predict(X)
        preds[name] = pred
        score = None
        if name != "Baseline (always ham)":
            score = common.spam_score(pipe, X)
            p, r, _ = precision_recall_curve(y == "spam", score)
            curves[name] = (p, r, average_precision_score(y == "spam", score))
        m = metrics(y, pred, score)
        lo, hi = bootstrap_ci(y, pred)
        rows.append({"model": name, **m, "f1_95%_CI": f"{lo:.3f}–{hi:.3f}"})
    table = pd.DataFrame(rows)
    table.to_csv(common.RESULTS / "test_metrics.csv", index=False)

    plot_confusion(y, preds[best_name], best_name, common.RESULTS / "confusion_matrix.png")
    plot_pr_curves(curves, common.RESULTS / "precision_recall.png")
    plot_top_features(joblib.load(common.MODELS_DIR / MODEL_FILES["Logistic Regression"]),
                      common.RESULTS / "top_features.png")

    # Error analysis for the selected model
    wrong = test.assign(predicted=preds[best_name],
                        spam_score=common.spam_score(best_pipe, X).round(4))
    wrong = wrong[wrong["label"] != wrong["predicted"]].sort_values("spam_score")
    wrong.to_csv(common.RESULTS / "misclassified.csv", index=False)

    new = pd.DataFrame(NEW_EXAMPLES, columns=["expected", "message"])
    new["predicted"] = best_pipe.predict(new["message"])
    new["spam_score"] = common.spam_score(best_pipe, new["message"]).round(2)

    leak = leakage_check(best_pipe)
    leak.to_csv(common.RESULTS / "leakage_check.csv", index=False)

    fp = wrong[wrong["label"] == "ham"]
    fn = wrong[wrong["label"] == "spam"]
    report = [
        "# Phase 4 test results",
        "",
        f"Test set: {len(test)} unique messages ({(y == 'spam').sum()} spam, "
        f"{(y == 'ham').sum()} ham), never seen in training or model selection.",
        f"Model selected in Phase 3 by cross-validation: **{best_name}**.",
        "",
        "## Test metrics (spam is the positive class)",
        "",
        to_md(table),
        "",
        "AP = average precision (area under the precision-recall curve). The CI is a 95% "
        "bootstrap interval over 1,000 resamples of the test set; overlapping intervals "
        "mean the difference between models is not reliable at this test-set size.",
        "",
        "## Errors made by the selected model",
        "",
        f"Ham wrongly flagged as spam (false positives): {len(fp)}",
        "",
        *[f"- `{m[:120]}`" for m in fp["message"]],
        "",
        f"Spam that got through (false negatives): {len(fn)} "
        "(closest to the decision boundary first, at most 10):",
        "",
        *[f"- `{m[:120]}`" for m in fn.sort_values('spam_score', ascending=False)["message"].head(10)],
        "",
        "## Leakage check: why the original project scored 100%",
        "",
        to_md(leak),
        "",
        "## New hand-written messages (sanity check, not a metric)",
        "",
        to_md(new[["expected", "predicted", "spam_score", "message"]]),
        "",
    ]
    (common.RESULTS / "phase4_test_results.md").write_text("\n".join(report))

    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(f"\nSelected model ({best_name}): {len(fp)} false positives, {len(fn)} false negatives")
    print("\nLeakage check:")
    print(leak.round(3).to_string(index=False))
    print("\nNew messages:")
    print(new.to_string(index=False))
    print("\nPhase 4 complete -> results/phase4_test_results.md and figures in results/")


if __name__ == "__main__":
    main()
