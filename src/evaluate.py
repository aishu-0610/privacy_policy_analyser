"""Evaluate the final model on the held out test policies and save charts + tables.

Run:  python -m src.evaluate   (after python -m src.train)
"""
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import classification_report, multilabel_confusion_matrix  # noqa: E402

from src.config import (CATEGORIES, EXPLAINER_MODEL, FIGURES_DIR, FINAL_MODEL,  # noqa: E402
                        REPORTS_DIR, SHORT_NAMES)
from src.analyzer import build_vagueness_reference  # noqa: E402
from src.train import load_data, split_by_policy  # noqa: E402

SHORT = [SHORT_NAMES[c] for c in CATEGORIES]
BLUE, GREY = "#2f6fdf", "#9aa5b1"


def label_distribution(Y):
    counts = Y.sum(axis=0)
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(np.array(SHORT)[order], counts[order], color=BLUE)
    for i, v in enumerate(counts[order]):
        ax.text(v + 10, i, str(v), va="center", fontsize=9)
    ax.set_title("OPP-115: paragraphs per category (majority labels)")
    ax.set_xlabel("Paragraphs")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "label_distribution.png", dpi=150)
    plt.close(fig)


def per_category_f1(report: pd.DataFrame):
    r = report.loc[CATEGORIES].sort_values("f1-score")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([SHORT_NAMES[c] for c in r.index], r["f1-score"], color=BLUE)
    for i, (v, n) in enumerate(zip(r["f1-score"], r["support"])):
        ax.text(v + 0.01, i, f"{v:.2f}  (n={int(n)})", va="center", fontsize=9)
    ax.set_xlim(0, 1.15)
    ax.set_title("Test F1 per category (n = test paragraphs)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "f1_per_category.png", dpi=150)
    plt.close(fig)


def confusion_grid(Y, P):
    cms = multilabel_confusion_matrix(Y, P)
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for ax, cm, name in zip(axes.ravel(), cms, SHORT):
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black", fontsize=11)
        ax.set_title(name, fontsize=10)
        ax.set_xticks([0, 1], ["pred no", "pred yes"], fontsize=8)
        ax.set_yticks([0, 1], ["true no", "true yes"], fontsize=8)
    fig.suptitle("Confusion matrix per category (test set)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "confusion_matrices.png", dpi=130)
    plt.close(fig)


def model_comparison():
    df = pd.read_csv(REPORTS_DIR / "model_comparison.csv")
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(x - 0.2, df["cv_macro_f1"], 0.4, label="CV macro F1 (train)", color=GREY)
    ax.bar(x + 0.2, df["test_macro_f1"], 0.4, label="Test macro F1", color=BLUE)
    ax.set_xticks(x, [m.replace(" (", "\n(") for m in df["model"]], fontsize=8)
    ax.set_ylim(0, 1)
    ax.legend()
    ax.set_title("Tuned single models vs ensembles")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def top_words(explainer, k=10) -> str:
    vec = explainer.named_steps["vec"]
    ovr = explainer.named_steps["clf"]
    vocab = np.array(vec.get_feature_names_out())
    lines = ["# Top words per category (logistic regression weights)\n",
             "Words are stemmed, e.g. `third parti` = third party.\n",
             "| Category | Top 10 words / bigrams |", "| --- | --- |"]
    for name, est in zip(CATEGORIES, ovr.estimators_):
        top = vocab[np.argsort(est.coef_[0])[::-1][:k]]
        lines.append(f"| {name} | {', '.join(f'`{w}`' for w in top)} |")
    return "\n".join(lines) + "\n"


def error_examples(df_test, Y, P, n=20) -> str:
    """Saves wrong predictions so we can read them and understand the mistakes."""
    wrong = np.where((Y != P).any(axis=1))[0]
    rng = np.random.default_rng(0)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    lines = [f"# Error analysis: {len(pick)} random wrong predictions on the test set\n",
             "Read these and look for patterns. A summary of the patterns is in the README.\n"]
    for i in pick:
        true = [SHORT_NAMES[c] for c, y in zip(CATEGORIES, Y[i]) if y]
        pred = [SHORT_NAMES[c] for c, p in zip(CATEGORIES, P[i]) if p]
        text = df_test.iloc[i]["text"]
        lines += [f"**Policy:** {df_test.iloc[i]['policy']}  ",
                  f"**True:** {', '.join(true) or 'none'}  ",
                  f"**Predicted:** {', '.join(pred) or 'none'}  ",
                  f"> {text[:400]}{'...' if len(text) > 400 else ''}\n"]
    return "\n".join(lines)


def main():
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df, X, Y, groups = load_data()
    _, te = split_by_policy(X, Y, groups)
    bundle = joblib.load(FINAL_MODEL)
    model = bundle["model"]
    P = model.predict(X[te])

    report = pd.DataFrame(classification_report(Y[te], P, target_names=CATEGORIES, output_dict=True,
                                                zero_division=0)).T
    report.round(3).to_csv(REPORTS_DIR / "test_report_per_category.csv")
    print(f"Final model: {bundle['name']}")
    print(report.round(3).to_string())

    label_distribution(Y)
    per_category_f1(report)
    confusion_grid(Y[te], P)
    model_comparison()
    (REPORTS_DIR / "top_words.md").write_text(top_words(joblib.load(EXPLAINER_MODEL)))
    (REPORTS_DIR / "error_examples.md").write_text(error_examples(df.iloc[te], Y[te], P))
    json.dump({"micro_f1": round(report.loc["micro avg", "f1-score"], 4),
               "macro_f1": round(report.loc["macro avg", "f1-score"], 4)},
              open(REPORTS_DIR / "test_summary.json", "w"), indent=2)
    # Vagueness reference: how vague each of the 115 training policies is (used by the app)
    build_vagueness_reference(df.groupby("policy")["text"].apply(" ".join).tolist())
    print("Saved figures to reports/figures and tables to reports/")


if __name__ == "__main__":
    main()
