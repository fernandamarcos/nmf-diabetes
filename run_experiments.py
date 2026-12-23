"""Compare NMF solvers on the Diabetes 130-US Hospitals data.

  python run_experiments.py --quick               # short trial run
  python run_experiments.py                       # full run
  python run_experiments.py --csv my_file.csv     # use a local CSV

The readmission label is NEVER given to NMF. It is only used afterwards,
to see how patients readmitted within 30 days spread over the patterns.
"""
import argparse
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, roc_auc_score

import nmf
from preprocess import load

COLORS = {"MU": "#2a78d6", "PG": "#eb6834", "ANLS": "#1baf7a", "HALS": "#4a3aa7"}
STYLES = {"MU": "-", "PG": "--", "ANLS": "-.", "HALS": ":"}


def compare(X, ranks, seeds, args):
    rows, histories, labels = [], {}, {}
    for k, method, seed in itertools.product(ranks, nmf.METHODS, seeds):
        W, H, hist = nmf.fit(X, k, method, seed, args.max_iter, args.max_time)
        it, secs, err, res = hist[-1]
        rows.append(dict(k=k, method=method, seed=seed, iterations=int(it),
                         seconds=secs, rel_error=err, kkt_residual=res))
        histories[k, method, seed] = hist
        labels[k, method, seed] = W.argmax(1)     # dominant pattern of each person
        print(f"k={k} {method:4s} seed={seed}  it={int(it):4d}  "
              f"time={secs:6.2f}s  error={err:.4f}  kkt={res:.1e}", flush=True)
    runs = pd.DataFrame(rows)
    summary = runs.groupby(["k", "method"])[
        ["iterations", "seconds", "rel_error", "kkt_residual"]].mean()
    # stability: agreement of the groups obtained from different random starts
    for k, method in summary.index:
        pairs = itertools.combinations(seeds, 2)
        scores = [adjusted_rand_score(labels[k, method, a], labels[k, method, b])
                  for a, b in pairs]
        summary.loc[(k, method), "stability_ARI"] = np.mean(scores) if scores else np.nan
    return runs, summary, histories


def plot_comparison(histories, summary, k, out):
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    best = min(h[:, 2].min() for key, h in histories.items() if key[0] == k)
    for method in nmf.METHODS:
        h = histories[k, method, 0]
        style = dict(color=COLORS[method], ls=STYLES[method], lw=1.6, label=method)
        axes[0].loglog(h[1:, 1], h[1:, 2] - best + 1e-8, **style)
        axes[1].loglog(h[1:, 1], h[1:, 3], **style)
    axes[0].set_ylabel("error minus best found")
    axes[1].set_ylabel("relative KKT residual")
    for ax in axes:
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/convergence_k{k}.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    for method in nmf.METHODS:
        s = summary.xs(method, level="method")
        ax.plot(s.index, s["rel_error"], color=COLORS[method], ls=STYLES[method],
                marker="o", ms=4, label=method)
    ax.set_xlabel("number of patterns k")
    ax.set_ylabel("mean relative error")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{out}/error_vs_rank.png", dpi=200)
    plt.close(fig)


def analyse_patterns(X, y, names, k, seeds, args, out):
    fits = [nmf.fit(X, k, "HALS", s, args.max_iter, args.max_time) for s in seeds]
    W, H, _ = min(fits, key=lambda f: f[2][-1, 2])
    patterns = [f"P{j + 1}" for j in range(k)]

    fig, ax = plt.subplots(figsize=(9, 0.45 * k + 2.2))
    shown = H / (H.max(1, keepdims=True) + 1e-12)
    im = ax.imshow(shown, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(k), patterns)
    fig.colorbar(im, ax=ax, label="weight / row maximum")
    fig.tight_layout()
    fig.savefig(f"{out}/patterns_H.png", dpi=200)
    plt.close(fig)

    share = W / (W.sum(1, keepdims=True) + 1e-12)   # mix of patterns per person
    dominant = W.argmax(1)
    table = pd.DataFrame({
        "pattern": patterns,
        "mean_share_not_readmitted": share[y == 0].mean(0),
        "mean_share_readmitted": share[y == 1].mean(0),
        "people_dominant": np.bincount(dominant, minlength=k),
        "pct_readmitted_in_group": [100 * y[dominant == j].mean() if (dominant == j).any()
                                  else np.nan for j in range(k)],
        "AUC_of_weight": [roc_auc_score(y, share[:, j]) for j in range(k)],
    })
    # what each group of patients looks like: mean of every variable (scaled 0-1)
    profiles = pd.DataFrame(X, columns=names).groupby(dominant).mean()
    profiles.index = [patterns[j] for j in profiles.index]
    profiles.loc["all patients"] = X.mean(0)
    profiles.T.to_csv(f"{out}/group_profiles.csv")

    table.to_csv(f"{out}/readmission_by_pattern.csv", index=False)
    print("\n", table.round(3).to_string(index=False))
    print(f"Overall share readmitted within 30 days: {100 * y.mean():.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    pos = np.arange(k)
    axes[0].bar(pos - 0.2, table["mean_share_not_readmitted"], 0.38,
                color="#2a78d6", label="not readmitted <30d")
    axes[0].bar(pos + 0.2, table["mean_share_readmitted"], 0.38,
                color="#eb6834", label="readmitted <30d")
    axes[0].set_ylabel("mean share of pattern")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].bar(pos, table["pct_readmitted_in_group"], 0.6, color="#4a3aa7")
    axes[1].axhline(100 * y.mean(), color="gray", ls="--", lw=1)
    axes[1].set_ylabel("% readmitted in group")
    for ax in axes:
        ax.set_xticks(pos, patterns)
    fig.tight_layout()
    fig.savefig(f"{out}/readmission_by_pattern.png", dpi=200)
    plt.close(fig)

    # 2D view: principal components of the pattern shares, one panel per group
    centred = share - share.mean(0)
    _, vecs = np.linalg.eigh(centred.T @ centred)
    Z = centred @ vecs[:, ::-1][:, :2]
    print("\nComposition of the two components:")
    print(pd.DataFrame(vecs[:, ::-1][:, :2], index=patterns, columns=["c1", "c2"]).round(2))
    fig, axes = plt.subplots(1, 2, figsize=(7, 3), sharex=True, sharey=True)
    extent = (Z[:, 0].min(), Z[:, 0].max(), Z[:, 1].min(), Z[:, 1].max())
    for ax, value, title in zip(axes, (0, 1), ("not readmitted <30d", "readmitted <30d")):
        ax.hexbin(Z[y == value, 0], Z[y == value, 1], gridsize=45, bins="log",
                  extent=extent, cmap="Blues", mincnt=1)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("component 1")
    axes[0].set_ylabel("component 2")
    fig.tight_layout()
    fig.savefig(f"{out}/readmission_projection.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--k", type=int, default=5, help="rank used for the pattern analysis")
    p.add_argument("--max-iter", type=int, default=300)
    p.add_argument("--max-time", type=float, default=30.0)
    p.add_argument("--out", default="results_hospital")
    args = p.parse_args()

    X, y, names = load(args.csv)
    ranks, seeds = [2, 3, 4, 5, 6, 8], [0, 1, 2, 3, 4]
    if args.quick:
        keep = np.random.default_rng(0).choice(len(X), min(20000, len(X)), replace=False)
        X, y = X[keep], y[keep]
        ranks, seeds = [3, 5], [0, 1]
        args.max_iter = min(args.max_iter, 100)
    if args.k not in ranks:
        ranks = sorted(ranks + [args.k])
    os.makedirs(args.out, exist_ok=True)
    print(f"X: {X.shape[0]} patients x {X.shape[1]} variables")

    runs, summary, histories = compare(X, ranks, seeds, args)
    runs.to_csv(f"{args.out}/runs.csv", index=False)
    summary.to_csv(f"{args.out}/summary.csv")
    print("\n", summary.round(4).to_string())
    plot_comparison(histories, summary, args.k, args.out)
    analyse_patterns(X, y, names, args.k, seeds, args, args.out)
    print(f"\nDone. Figures and tables are in '{args.out}/'.")


if __name__ == "__main__":
    main()