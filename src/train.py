"""Full training run: baselines -> tuning -> ensembles -> pick final model -> test once.

Run:  python -m src.train
Outputs go to models/ and reports/.

Key idea: paragraphs from the SAME policy are very similar (same company, same
writing style). If one policy had paragraphs in both train and test, the score
would look better than it really is. So every split here is BY POLICY:
GroupShuffleSplit for train/test, GroupKFold for cross validation.
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_validate

from src import models as M
from src.config import (CATEGORIES, EXPLAINER_MODEL, FINAL_MODEL, MODELS_DIR, N_FOLDS,
                        PROCESSED_CSV, RANDOM_STATE, REPORTS_DIR, TEST_SIZE)

SCORING = {"micro_f1": "f1_micro", "macro_f1": "f1_macro"}


def load_data():
    df = pd.read_csv(PROCESSED_CSV)
    X = df["clean_text"].fillna("").to_numpy()
    Y = df[CATEGORIES].to_numpy()
    groups = df["policy"].to_numpy()
    return df, X, Y, groups


def split_by_policy(X, Y, groups):
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(X, Y, groups))
    return train_idx, test_idx


def cv_score(model, X, Y, groups) -> dict:
    res = cross_validate(model, X, Y, groups=groups, cv=GroupKFold(N_FOLDS), scoring=SCORING, n_jobs=1)
    return {k: round(float(np.mean(res[f"test_{k}"])), 4) for k in SCORING}


def run_baselines(X, Y, groups) -> pd.DataFrame:
    """Default settings only. Answers: BoW or TF-IDF? unigrams or bigrams? which model?"""
    features = {
        "BoW (1-gram)": ("bow", {"ngram_range": (1, 1)}),
        "TF-IDF (1-gram)": ("tfidf", {"ngram_range": (1, 1)}),
        "TF-IDF (1+2-gram)": ("tfidf", {"ngram_range": (1, 2)}),
    }
    classifiers = {"Naive Bayes": M.naive_bayes, "Logistic Regression": M.logistic_regression,
                   "Linear SVM": M.linear_svm}
    rows = []
    for fname, (kind, kw) in features.items():
        for cname, make in classifiers.items():
            scores = cv_score(M.pipeline(M.vectorizer(kind, **kw), make()), X, Y, groups)
            rows.append({"features": fname, "model": cname, **scores})
            print(f"  {fname:18s} {cname:20s} {scores}")
    return pd.DataFrame(rows)


def tune(X, Y, groups) -> dict:
    """GridSearchCV with GroupKFold. Tunes the vectorizer and the model together."""
    vec_grid = {
        "vec__ngram_range": [(1, 1), (1, 2)],
        "vec__min_df": [1, 2, 3],
        "vec__sublinear_tf": [False, True],
    }
    grids = {
        "nb": (M.naive_bayes(), {"clf__estimator__alpha": [0.01, 0.05, 0.1, 0.5, 1.0]}),
        "lr": (M.logistic_regression(), {"clf__estimator__C": [0.5, 1, 2, 5, 10, 20]}),
        "svm": (M.linear_svm(), {"clf__estimator__C": [0.05, 0.1, 0.25, 0.5, 1]}),
    }
    results = {}
    for name, (clf, grid) in grids.items():
        gs = GridSearchCV(M.pipeline(M.vectorizer("tfidf"), clf), {**vec_grid, **grid},
                          cv=GroupKFold(N_FOLDS), scoring="f1_macro", n_jobs=-1, refit=False)
        gs.fit(X, Y, groups=groups)
        results[name] = {"best_params": gs.best_params_, "cv_macro_f1": round(float(gs.best_score_), 4)}
        print(f"  {name}: {results[name]}")
    return results


def tuned_models(tuning: dict) -> dict:
    def vec_params(p):
        return {k.replace("vec__", ""): v for k, v in p.items() if k.startswith("vec__")}

    p = {n: tuning[n]["best_params"] for n in ("nb", "lr", "svm")}
    ens_params = {"nb_alpha": p["nb"]["clf__estimator__alpha"], "lr_C": p["lr"]["clf__estimator__C"],
                  "svm_C": p["svm"]["clf__estimator__C"]}
    shared_vec = vec_params(p["lr"])  # ensembles share one vectorizer: the best one for LR
    return {
        "Naive Bayes (tuned)": M.pipeline(M.vectorizer("tfidf", **vec_params(p["nb"])),
                                          M.naive_bayes(ens_params["nb_alpha"])),
        "Logistic Regression (tuned)": M.pipeline(M.vectorizer("tfidf", **vec_params(p["lr"])),
                                                  M.logistic_regression(ens_params["lr_C"])),
        "Linear SVM (tuned)": M.pipeline(M.vectorizer("tfidf", **vec_params(p["svm"])),
                                         M.linear_svm(ens_params["svm_C"])),
        "Soft voting (NB+LR+SVM)": M.soft_voting(shared_vec, ens_params),
        "Stacking (NB+LR+SVM)": M.stacking(shared_vec, ens_params),
    }


def test_scores(model, X, Y) -> dict:
    P = model.predict(X)
    return {
        "micro_f1": round(f1_score(Y, P, average="micro", zero_division=0), 4),
        "macro_f1": round(f1_score(Y, P, average="macro", zero_division=0), 4),
        "micro_precision": round(precision_score(Y, P, average="micro", zero_division=0), 4),
        "micro_recall": round(recall_score(Y, P, average="micro", zero_division=0), 4),
    }


def main():
    t0 = time.time()
    MODELS_DIR.mkdir(exist_ok=True)
    REPORTS_DIR.mkdir(exist_ok=True)

    df, X, Y, groups = load_data()
    tr, te = split_by_policy(X, Y, groups)
    Xtr, Ytr, gtr, Xte, Yte = X[tr], Y[tr], groups[tr], X[te], Y[te]
    print(f"Train: {len(tr)} paragraphs / {len(set(gtr))} policies | Test: {len(te)} paragraphs / "
          f"{len(set(groups[te]))} policies")
    json.dump({"test_policies": sorted(set(groups[te]))}, open(REPORTS_DIR / "split.json", "w"), indent=2)

    print("\n1) Baselines (5-fold GroupKFold CV on train)")
    run_baselines(Xtr, Ytr, gtr).to_csv(REPORTS_DIR / "baselines.csv", index=False)

    print("\n2) Hyperparameter tuning (GridSearchCV + GroupKFold)")
    tuning = tune(Xtr, Ytr, gtr)
    json.dump(tuning, open(REPORTS_DIR / "tuning.json", "w"), indent=2, default=str)

    print("\n3) Tuned models + ensembles: CV on train, then the test set once")
    candidates = tuned_models(tuning)
    rows, fitted = [], {}
    for name, model in candidates.items():
        cv = cv_score(model, Xtr, Ytr, gtr)
        model.fit(Xtr, Ytr)
        fitted[name] = model
        row = {"model": name, "cv_micro_f1": cv["micro_f1"], "cv_macro_f1": cv["macro_f1"],
               **{f"test_{k}": v for k, v in test_scores(model, Xte, Yte).items()}}
        rows.append(row)
        print(f"  {row}")
    comparison = pd.DataFrame(rows)
    comparison.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    # 4) Choose the final model on CV macro F1 (NOT on the test set, that would be cheating).
    # If an ensemble is not clearly better (> 0.01), keep the simpler single model.
    best = comparison.sort_values("cv_macro_f1", ascending=False).iloc[0]
    singles = comparison[~comparison["model"].str.contains("voting|Stacking")]
    best_single = singles.sort_values("cv_macro_f1", ascending=False).iloc[0]
    final_name = best["model"] if best["cv_macro_f1"] - best_single["cv_macro_f1"] > 0.01 else best_single["model"]
    # Logistic regression gives real probabilities and readable word weights (used for the
    # app's confidence and evidence). If it is within 0.005 of the winner, that is a tie: prefer it.
    lr = comparison.set_index("model").loc["Logistic Regression (tuned)"]
    if comparison.set_index("model").loc[final_name, "cv_macro_f1"] - lr["cv_macro_f1"] <= 0.005:
        final_name = "Logistic Regression (tuned)"
    print(f"\nFinal model: {final_name}")

    joblib.dump({"name": final_name, "model": fitted[final_name], "categories": CATEGORIES}, FINAL_MODEL)
    # The tuned logistic regression is also saved for evidence highlighting:
    # its weights tell us which words pushed a paragraph into a category.
    joblib.dump(fitted["Logistic Regression (tuned)"], EXPLAINER_MODEL)
    json.dump({"final_model": final_name, "minutes": round((time.time() - t0) / 60, 1)},
              open(REPORTS_DIR / "final.json", "w"), indent=2)
    print(f"Done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
