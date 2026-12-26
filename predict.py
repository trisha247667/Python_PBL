"""Classify new messages with the model selected in Phase 3.

    python predict.py "WINNER! Claim your £1000 prize now at www.win.com"
    python predict.py            # interactive: type messages, empty line to quit

Run run_all.py (or Phases 2-3) first so outputs/models/best_model.joblib exists.
"""
import sys

import joblib

import common


def load():
    if not common.BEST_MODEL.exists():
        sys.exit("No trained model found. Run `python run_all.py` first.")
    saved = joblib.load(common.BEST_MODEL)
    return saved["name"], saved["pipeline"]


def classify(pipeline, messages):
    labels = pipeline.predict(messages)
    scores = common.spam_score(pipeline, messages)
    return list(zip(messages, labels, scores))


def main():
    name, pipeline = load()
    score_kind = "probability of spam" if hasattr(pipeline[-1], "predict_proba") \
        else "distance from boundary, >0 means spam"
    print(f"Model: {name}  (score = {score_kind})")

    if len(sys.argv) > 1:
        messages = sys.argv[1:]
    else:
        messages = []
        print("Type a message and press Enter (empty line to quit).")
        while True:
            try:
                line = input("> ").strip()
            except EOFError:
                break
            if not line:
                break
            for msg, label, score in classify(pipeline, [line]):
                print(f"  {label.upper():<4}  score {score:+.2f}")
        return

    for msg, label, score in classify(pipeline, messages):
        print(f"{label.upper():<4}  score {score:+.2f}  | {msg}")


if __name__ == "__main__":
    main()
