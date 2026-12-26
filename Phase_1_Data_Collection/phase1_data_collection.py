"""Phase 1 - Data collection and quality check.

Loads the raw dataset, checks it for problems (missing values, unknown labels,
duplicates, class imbalance) and writes a short report plus a chart of the
class balance. Run from the repository root:

    python Phase_1_Data_Collection/phase1_data_collection.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import common
from plot_style import apply_style, COLORS


def load_raw(path=common.RAW_DATA) -> pd.DataFrame:
    df = pd.read_csv(path)
    expected = {"label", "message"}
    if not expected.issubset(df.columns):
        raise ValueError(f"{path.name} must have columns {expected}, found {list(df.columns)}")
    return df[["label", "message"]]


def quality_report(df: pd.DataFrame, name: str) -> dict:
    """Numbers that tell us whether the dataset can be trusted."""
    counts = df["label"].value_counts()
    unique_per_class = df.groupby("label")["message"].nunique()
    return {
        "dataset": name,
        "rows": len(df),
        "missing_values": int(df.isna().sum().sum()),
        "labels": sorted(df["label"].unique().tolist()),
        "rows_per_class": counts.to_dict(),
        "unique_messages": int(df["message"].nunique()),
        "unique_per_class": unique_per_class.to_dict(),
        "duplicate_rows": int(df.duplicated(subset="message").sum()),
        "spam_share_after_dedup": round(
            float((df.drop_duplicates("message")["label"] == "spam").mean()), 3),
        "messages_with_both_labels": int(
            (df.groupby("message")["label"].nunique() > 1).sum()),
        "median_length_chars": df.groupby("label")["message"]
                                 .apply(lambda s: int(s.str.len().median())).to_dict(),
    }


def plot_class_balance(df: pd.DataFrame, out: Path):
    apply_style()
    dedup = df.drop_duplicates("message")
    counts = dedup["label"].value_counts().reindex(["ham", "spam"])
    fig, ax = plt.subplots(figsize=(5.5, 2.4))
    bars = ax.barh(counts.index, counts.values, color=COLORS["series1"], height=0.5)
    for bar, v in zip(bars, counts.values):
        ax.text(v + counts.max() * 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:,}  ({v / counts.sum():.0%})", va="center", color=COLORS["text2"])
    ax.set_xlim(0, counts.max() * 1.25)
    ax.invert_yaxis()
    ax.set_xlabel("Unique messages")
    ax.set_title("Class balance after removing duplicates", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    common.RESULTS.mkdir(exist_ok=True)
    lines = []
    for path, name in [(common.RAW_DATA, "UCI SMS Spam Collection (used)"),
                       (common.SYNTHETIC_DATA, "spam_dataset_1000.csv (original, not used)")]:
        r = quality_report(load_raw(path), name)
        lines.append(f"## {r.pop('dataset')}")
        lines += [f"- {k}: {v}" for k, v in r.items()]
        lines.append("")
    report = "\n".join(lines)
    (common.RESULTS / "phase1_data_report.md").write_text("# Phase 1 data report\n\n" + report)
    plot_class_balance(load_raw(), common.RESULTS / "class_balance.png")
    print(report)
    print("Phase 1 complete -> results/phase1_data_report.md, results/class_balance.png")


if __name__ == "__main__":
    main()
