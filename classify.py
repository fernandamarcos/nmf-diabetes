"""Can NMF representations separate patients readmitted within 30 days from the rest?

  python classify.py                 # full data
  python classify.py --quick         # trial on 20,000 rows
  python classify.py --csv file.csv  # local CSV

Compares a logistic regression on
  (a) all the preprocessed variables (baseline),
  (b) NMF weights, label not used,
  (c) semi-supervised NMF weights:  min ||X - WH||^2 + lam*||Y - WB||^2,  W,H,B >= 0
      which is ordinary NMF of the augmented matrix [X, sqrt(lam) Y].
Data are split 60/20/20. NMF sees only the training part, lam is chosen on the
validation part, and the test part is what you report.
"""
import argparse
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

import nmf
from preprocess import load


def weights(X, H):
    """Weights of each person with the patterns H fixed (a convex NNLS problem)."""
    return nmf.nnls_bpp(H @ H.T, X @ H.T)


def evaluate(F, y, train, part):
    clf = LogisticRegression(class_weight="balanced", max_iter=5000, C=10.0)
    scale = F[train].std(0) + 1e-12
    clf.fit(F[train] / scale, y[train])
    score = clf.predict_proba(F[part] / scale)[:, 1]
    return dict(AUC=roc_auc_score(y[part], score),
                avg_precision=average_precision_score(y[part], score),
                balanced_acc=balanced_accuracy_score(y[part], score > 0.5))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--out", default="results_hospital")
    args = p.parse_args()

    X, y, _ = load(args.csv)
    if args.quick:
        keep = np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False)
        X, y = X[keep], y[keep]
    ks = [3, 5] if args.quick else [2, 3, 5, 8, 10]
    lambdas = [0.1, 1.0, 10.0, 100.0, 1000.0]

    idx = np.arange(len(y))
    train, rest = train_test_split(idx, test_size=0.4, stratify=y, random_state=0)
    val, test = train_test_split(rest, test_size=0.5, stratify=y[rest], random_state=0)
    Y = np.column_stack([1 - y, y]).astype(float)

    rows = [dict(method="original variables", k=X.shape[1], lam=np.nan,
                 **evaluate(X, y, train, test))]
    for k in ks:
        _, H, _ = nmf.fit(X[train], k, "HALS")
        rows.append(dict(method="NMF", k=k, lam=0.0,
                         **evaluate(weights(X, H), y, train, test)))
        best = None
        for lam in lambdas:
            augmented = np.hstack([X[train], np.sqrt(lam) * Y[train]])
            _, H, _ = nmf.fit(augmented, k, "HALS")
            # labels are dropped here: everyone's weights come from X alone
            F = weights(X, H[:, :X.shape[1]])
            auc = evaluate(F, y, train, val)["AUC"]
            if best is None or auc > best[0]:
                best = (auc, lam, F)
        rows.append(dict(method="semi-supervised NMF", k=k, lam=best[1],
                         **evaluate(best[2], y, train, test)))
        print(f"k={k} done", flush=True)

    table = pd.DataFrame(rows)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(f"{args.out}/classification.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
