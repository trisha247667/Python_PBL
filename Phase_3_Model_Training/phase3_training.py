"""Phase 3 - Model training and selection.

Each model is a scikit-learn Pipeline: TfidfVectorizer -> classifier. Because
TF-IDF sits inside the pipeline, cross-validation refits it on each training
fold, so no information from the validation fold leaks in.

Models compared:
  * Majority-class baseline (always predicts "ham"): the score to beat.
  * Multinomial Naive Bayes: the classic fast baseline for text.
  * Logistic Regression.
  * Linear SVM (LinearSVC): the usual SVM choice for sparse, high-dimensional
    text. The original project's SVC() used an RBF kernel, which is slower
    and generally no better on TF-IDF features.

Hyperparameters (cleaning method, n-gram range, regularisation strength) are
tuned with stratified 5-fold cross-validation on the TRAINING set only. The
scoring metric is F1 for the spam class: accuracy is misleading when about
87% of messages are ham (the baseline already gets ~87%).

The test set is not touched here. It is used once, in Phase 4.

Run from the repository root:

    python Phase_3_Model_Training/phase3_training.py
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import common

CLEANER_OPTIONS = [common.clean_basic, common.clean_normalized]


def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=common.clean_normalized,
                                  sublinear_tf=True, min_df=1)),
        ("clf", clf),
    ])


def search_spaces() -> dict:
    """Name -> (pipeline, parameter grid)."""
    shared = {
        "tfidf__preprocessor": CLEANER_OPTIONS,
        "tfidf__ngram_range": [(1, 1), (1, 2)],
    }
    return {
        "Baseline (always ham)": (make_pipeline(DummyClassifier(strategy="most_frequent")), {}),
        "Naive Bayes": (make_pipeline(MultinomialNB()),
                        {**shared, "clf__alpha": [0.001, 0.01, 0.1, 1.0]}),
        "Logistic Regression": (make_pipeline(LogisticRegression(max_iter=2000)),
                                {**shared, "clf__C": [1, 10, 100, 1000],
                                 "clf__class_weight": [None, "balanced"]}),
        "Linear SVM": (make_pipeline(LinearSVC(max_iter=20000, random_state=common.RANDOM_STATE)),
                       {**shared, "clf__C": [0.1, 1, 10, 100],
                        "clf__class_weight": [None, "balanced"]}),
    }


def file_name(model_name: str) -> str:
    return (model_name.lower().replace(" ", "_")
            .replace("(", "").replace(")", "") + ".joblib")


def to_jsonable(params: dict) -> dict:
    """Best parameters as plain JSON values (functions -> their names)."""
    out = {}
    for k, v in params.items():
        if callable(v):
            v = v.__name__
        elif isinstance(v, tuple):
            v = list(v)
        out[k] = v
    return out


def pipeline_from_config(config: dict) -> Pipeline:
    """Rebuild an untrained pipeline from results/best_model_config.json.

    Used by the web demo, so it can train the exact model Phase 3 selected
    without shipping a pickled model file (pickles can break across
    scikit-learn versions).
    """
    params = {}
    for k, v in config["params"].items():
        if k == "tfidf__preprocessor":
            v = getattr(common, v)
        elif k == "tfidf__ngram_range":
            v = tuple(v)
        params[k] = v
    pipe, _ = search_spaces()[config["model"]]
    return pipe.set_params(**params)


def describe(params: dict) -> str:
    out = []
    for k, v in params.items():
        k = k.split("__", 1)[1]
        out.append(f"{k}={getattr(v, '__name__', v)}")
    return ", ".join(out) or "-"


def main():
    train = pd.read_csv(common.TRAIN_CSV)
    X, y = train["message"], train["label"]
    common.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    common.RESULTS.mkdir(exist_ok=True)

    cv = StratifiedKFold(n_splits=common.CV_FOLDS, shuffle=True,
                         random_state=common.RANDOM_STATE)
    scoring = {
        "f1_spam": make_scorer(f1_score, pos_label=common.POS_LABEL, zero_division=0),
        "accuracy": "accuracy",
    }

    rows, ablation, best_params = [], [], {}
    for name, (pipe, grid) in search_spaces().items():
        t0 = time.time()
        search = GridSearchCV(pipe, grid, scoring=scoring, refit="f1_spam",
                              cv=cv, n_jobs=-1)
        search.fit(X, y)
        i = search.best_index_
        res = search.cv_results_
        rows.append({
            "model": name,
            "cv_f1_spam": res["mean_test_f1_spam"][i],
            "cv_f1_std": res["std_test_f1_spam"][i],
            "cv_accuracy": res["mean_test_accuracy"][i],
            "best_params": describe(search.best_params_),
            "seconds": round(time.time() - t0, 1),
        })
        # Did the extra cleaning step actually help? Best score with each cleaner.
        if grid:
            cleaners = [p["tfidf__preprocessor"].__name__ for p in res["params"]]
            df = pd.DataFrame({"cleaner": cleaners, "f1": res["mean_test_f1_spam"]})
            for cleaner, f1 in df.groupby("cleaner")["f1"].max().items():
                ablation.append({"model": name, "cleaner": cleaner, "best_cv_f1_spam": f1})

        best_params[name] = to_jsonable(search.best_params_)
        joblib.dump(search.best_estimator_, common.MODELS_DIR / file_name(name))
        print(f"{name:<24} CV F1(spam) = {rows[-1]['cv_f1_spam']:.3f} "
              f"± {rows[-1]['cv_f1_std']:.3f}   [{rows[-1]['best_params']}]")

    results = pd.DataFrame(rows).sort_values("cv_f1_spam", ascending=False)
    results.to_csv(common.RESULTS / "phase3_cv_results.csv", index=False)
    pd.DataFrame(ablation).to_csv(common.RESULTS / "phase3_cleaning_ablation.csv", index=False)

    best_name = results.iloc[0]["model"]
    joblib.dump({"name": best_name,
                 "pipeline": joblib.load(common.MODELS_DIR / file_name(best_name))},
                common.BEST_MODEL)
    config = {"model": best_name, "params": best_params[best_name],
              "cv_f1_spam": round(float(results.iloc[0]["cv_f1_spam"]), 4)}
    common.BEST_CONFIG.write_text(json.dumps(config, indent=2) + "\n")

    print("\nCleaning ablation (best CV F1 for spam with each cleaner):")
    print(pd.DataFrame(ablation).pivot(index="model", columns="cleaner",
                                       values="best_cv_f1_spam").round(3).to_string())
    print(f"\nSelected by cross-validation: {best_name}")
    print("Phase 3 complete -> outputs/models/, results/phase3_cv_results.csv, "
          "results/best_model_config.json")


if __name__ == "__main__":
    main()
