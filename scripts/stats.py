"""Significance tests and confidence intervals quoted in the report.

Run from the repo root on Delta after the queues have finished:
    python scripts/stats.py
Reads runs/<tag>/results.json (single runs), runs/ensemble/probs.npz and runs/ens6/probs.npz
(ensemble test probabilities written by ensemble.py / ensemble6.py) and
report_figures/ft_results.csv (CLIP fine-tuning runs).

Tests:
  * Welch's t-test over seeds for single models (test accuracy, or a Task 2B metric).
  * McNemar's test (chi-square with continuity correction) on the paired test predictions of two
    ensembles.
  * 95% normal-approximation confidence interval for one run's test accuracy.
"""
import csv, json, math, os, sys

import numpy as np
from scipy import stats

RUNS = sys.argv[1] if len(sys.argv) > 1 else "runs"
SEEDS3 = ["42", "7", "123"]
SEEDS8 = SEEDS3 + ["1", "2", "3", "4", "5"]


def acc(tag):
    with open(os.path.join(RUNS, tag, "results.json")) as f:
        return 100 * json.load(f)["test_acc"]


def welch(name, a, b):
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    print(f"{name:55s} {np.mean(a):8.4g} vs {np.mean(b):8.4g}   Welch p = {p:.3f}")


def ci95(tag, n=5200):
    p = acc(tag) / 100
    h = 1.96 * math.sqrt(p * (1 - p) / n)
    print(f"{'95% CI ' + tag:55s} {100 * p:.2f}% [{100 * (p - h):.2f}, {100 * (p + h):.2f}]")


def mcnemar(name, npz, a, b):
    y = npz["y_test"]
    pred = lambda ms: np.mean([npz[f"{m}__test"] for m in ms], 0).argmax(1)
    ca, cb = pred(a) == y, pred(b) == y
    n10, n01 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    chi2 = (abs(n10 - n01) - 1) ** 2 / (n10 + n01)
    p = stats.chi2.sf(chi2, 1)
    print(f"{name:55s} {100 * ca.mean():6.2f} vs {100 * cb.mean():6.2f}   McNemar p = {p:.3f}")


def main():
    t = lambda pre, seeds: [acc(f"{pre}{s}") for s in seeds]
    cnn_none = [acc("r2_shared"), acc("r2_shared_s7"), acc("r2_shared_s123")]
    zs, fcn, fcz = t("zsess_s", SEEDS3), t("fc_none_s", SEEDS3), t("fc_zsess_s", SEEDS3)

    print("== Task 1, single models (3 seeds) ==")
    welch("CNN-Tr + z-score vs FC baseline", zs, fcn)
    welch("CNN-Tr + z-score vs CNN-Tr no normalization", zs, cnn_none)
    welch("CNN-Tr + Euclidean alignment vs no normalization", t("ea_s", SEEDS3), cnn_none)
    welch("FC + z-score vs FC baseline", fcz, fcn)
    welch("CNN-Tr + z-score vs FC + z-score", zs, fcz)
    if all(os.path.exists(os.path.join(RUNS, f"zsess_s{s}", "results.json")) for s in SEEDS8):
        print("== Task 1, single models (8 seeds, queue4) ==")
        welch("CNN-Tr + z-score vs FC baseline", t("zsess_s", SEEDS8), t("fc_none_s", SEEDS8))
    ci95("zsess_s7")

    e = os.path.join(RUNS, "ensemble", "probs.npz")
    if os.path.exists(e):
        print("== Task 1, ensembles (queue3) ==")
        npz = np.load(e)
        c3, f3, fz3 = [f"zsess_s{s}" for s in SEEDS3], [f"fc_none_s{s}" for s in SEEDS3], [f"fc_zsess_s{s}" for s in SEEDS3]
        mcnemar("CNN-Tr z-score (3) vs FC baseline (3)", npz, c3, f3)
        mcnemar("CNN-Tr + FC z-scored (6) vs FC baseline (3)", npz, c3 + fz3, f3)
        mcnemar("CNN-Tr + FC z-scored (6) vs CNN-Tr z-score (3)", npz, c3 + fz3, c3)
    e = os.path.join(RUNS, "ens6", "probs.npz")
    if os.path.exists(e):
        print("== Task 1, seed-count control (queue4) ==")
        npz = np.load(e)
        c3, n3 = [f"zsess_s{s}" for s in SEEDS3], [f"zsess_s{s}" for s in ["1", "2", "3"]]
        fz3, fzn = [f"fc_zsess_s{s}" for s in SEEDS3], [f"fc_zsess_s{s}" for s in ["1", "2", "3"]]
        fn6 = [f"fc_none_s{s}" for s in SEEDS3 + ["1", "2", "3"]]
        mcnemar("CNN-Tr + FC z-scored (6) vs CNN-Tr z-score (6)", npz, c3 + fz3, c3 + n3)
        mcnemar("CNN-Tr + FC z-scored, new seeds (6) vs CNN-Tr (6)", npz, n3 + fzn, c3 + n3)
        mcnemar("CNN-Tr z-score (6) vs FC baseline (6)", npz, c3 + n3, fn6)
        mcnemar("CNN-Tr + FC z-scored (6) vs FC baseline (6)", npz, c3 + fz3, fn6)

    f = os.path.join("report_figures", "ft_results.csv")
    if os.path.exists(f):
        print("== Task 2B, CLIP fine-tuning vs frozen CLIP (3 seeds) ==")
        rows = list(csv.DictReader(open(f)))
        col = lambda cfg, m: [float(r[m]) for r in rows if r["clip_config"] == cfg]
        for cfg in ("last1", "last2", "lora8"):
            for m in ("classMAP", "classR@1", "classR@5", "median_rank"):
                welch(f"{cfg} vs frozen: {m}", col(cfg, m), col("frozen", m))


if __name__ == "__main__":
    main()
