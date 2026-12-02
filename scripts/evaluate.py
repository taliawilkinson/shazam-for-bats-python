"""Run the classification experiments and write results/metrics.csv.

Usage:  python scripts/evaluate.py

A and B reproduce the MATLAB report. C to F stress-test that result.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             balanced_accuracy_score, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from batcalls.classify import FEATURES, make_knn

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42


def bootstrap_ci(y, pred, n_boot=2000, seed=SEED):
    """95% bootstrap interval for accuracy: resample test calls with replacement."""
    rng = np.random.default_rng(seed)
    correct = (np.asarray(y) == np.asarray(pred)).astype(float)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(axis=1)
    return np.percentile(accs, [2.5, 97.5])


def evaluate(name, model, train, test, features=FEATURES, plot=False):
    """Fit on train, score on test, return one row of metrics."""
    model.fit(train[features], train["band"])
    pred = model.predict(test[features])
    y = test["band"]
    if plot:
        disp = ConfusionMatrixDisplay.from_predictions(y, pred, xticks_rotation=20)
        disp.ax_.set_title(name)
        disp.figure_.tight_layout()
        disp.figure_.savefig(RESULTS / "figures" / f"confusion_{name}.png", dpi=150)
        plt.close(disp.figure_)
    lo, hi = bootstrap_ci(y, pred)
    return {
        "experiment": name,
        "n_train": len(train),
        "n_test": len(test),
        "accuracy": accuracy_score(y, pred),
        "acc_ci_low": lo,
        "acc_ci_high": hi,
        "balanced_accuracy": balanced_accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro"),
    }


def main():
    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "data" / "calls.csv", dtype={"date": str})
    night1 = df[df["date"] == "20251214"]
    night2 = df[df["date"] == "20251215"]
    rows = []

    print("Calls per night and band:")
    print(pd.crosstab(df["date"], df["band"]).to_string(), "\n")

    # A. Random 80/20 hold-out (fig5_classify.m), stratified by band.
    train, test = train_test_split(df, test_size=0.2, random_state=SEED, stratify=df["band"])
    rows.append(evaluate("A_random_80_20", make_knn(5), train, test, plot=True))

    # B. Train on night 1, test on unseen night 2 (fig6_traintest_nights.m).
    rows.append(evaluate("B_night1_to_night2", make_knn(5), night1, night2, plot=True))

    # C. Majority-class baseline on the B split: always predict the commonest band.
    rows.append(evaluate("C_majority_baseline", DummyClassifier(strategy="most_frequent"), night1, night2))

    # D. Reverse direction: train on night 2, test on night 1.
    rows.append(evaluate("D_night2_to_night1", make_knn(5), night2, night1, plot=True))

    # E. Choose k by 5-fold stratified CV on night 1 only, then test once on night 2.
    #    Night 2 must not influence k, or the "unseen" test is no longer unseen.
    search = GridSearchCV(make_knn(), {"kneighborsclassifier__n_neighbors": [1, 3, 5, 7, 9, 15, 21]},
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          scoring="balanced_accuracy")
    search.fit(night1[FEATURES], night1["band"])
    best_k = search.best_params_["kneighborsclassifier__n_neighbors"]
    row = evaluate(f"E_cv_chosen_k{best_k}", make_knn(best_k), night1, night2)
    rows.append(row)

    # F. ZCR only: for a tonal call ZCR ~= 2f/fs, so it is a proxy for frequency.
    rows.append(evaluate("F_zcr_only", make_knn(5), night1, night2, features=["zcr"]))

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "metrics.csv", index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nCV-chosen k = {best_k}; corr(zcr, peak_freq) = {df['zcr'].corr(df['peak_freq_khz']):.2f}")


if __name__ == "__main__":
    main()
