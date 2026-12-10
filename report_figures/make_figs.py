"""Task 1 report figures for the final model (CNN-Transformer + session z-score) vs the FC baseline.
Input: figdata.json printed by dump_figdata.py on Delta (values copied from runs/*/results.json)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = json.load(open("figdata.json"))
INK, MUTED, BASE, OURS = "#1f2040", "#4a4e6e", "#474b6e", "#6c63ff"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": "#8a8db0", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
subs = [s.replace("sub-", "") for s in D["subjects"]]

# ---- per-subject accuracy: mean over 3 seeds, error bar = min..max over seeds
def stack(prefix):
    return np.array([D[f"{prefix}_s{s}"]["ps"] for s in (42, 7, 123)]) * 100
fc, ours = stack("fc_none"), stack("zsess")
x = np.arange(len(subs)); w = 0.4
fig, ax = plt.subplots(figsize=(8.2, 3.3))
for arr, off, col, lab in [(fc, -w / 2, BASE, "FC baseline"), (ours, w / 2, OURS, "CNN–Transformer + session z-score")]:
    m = arr.mean(0)
    ax.bar(x + off, m, w * 0.95, color=col, label=lab, zorder=2)
    ax.errorbar(x + off, m, yerr=[m - arr.min(0), arr.max(0) - m], fmt="none", ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
ax.axhline(5, ls="--", color="#9a9cb8", lw=1.2, zorder=1, label="chance (5%)")
ax.set_xticks(x, subs); ax.set_xlabel("subject"); ax.set_ylabel("test accuracy (%)")
ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
ax.set_ylim(0, max(fc.max(), ours.max()) + 3)
fig.tight_layout(); fig.savefig("figures/per_subject.png", dpi=200); plt.close(fig)

# ---- training curves for the validation-selected seed of each model
fig, ax = plt.subplots(figsize=(8.2, 3.3))
for key, col, lab in [("fc_none_s42", BASE, "FC baseline"), ("zsess_s7", OURS, "Ours")]:
    tr, va = np.array(D[key]["tr"]) * 100, np.array(D[key]["va"]) * 100
    ep = np.arange(1, len(tr) + 1)
    ax.plot(ep, tr, ls="--", color=col, lw=2, label=f"{lab}, train")
    ax.plot(ep, va, color=col, lw=2, label=f"{lab}, val")
    b = D[key]["best_epoch"]; ax.plot([b], [va[b - 1]], "o", color=col, ms=5, zorder=4)
ax.axhline(5, ls=":", color="#9a9cb8", lw=1.2)
ax.set_xlabel("epoch"); ax.set_ylabel("accuracy (%)")
ax.legend(frameon=False, ncol=2, fontsize=10, loc="center right")
fig.tight_layout(); fig.savefig("figures/curves.png", dpi=200); plt.close(fig)

# ---- confusion matrix of the validation-selected model (row-normalised)
CLASSES = D.get("classes") or [str(i) for i in range(20)]
cm = np.array(D["zsess_s7"]["cm"], dtype=float); cmn = cm / cm.sum(1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(6.2, 5.4))
im = ax.imshow(cmn, cmap="Purples", vmin=0, vmax=max(25, cmn.max()))
ax.set_xticks(range(20), CLASSES, rotation=90, fontsize=8); ax.set_yticks(range(20), CLASSES, fontsize=8)
ax.set_xlabel("predicted"); ax.set_ylabel("true")
off = cm.copy(); np.fill_diagonal(off, 0); i, j = np.unravel_index(off.argmax(), off.shape)
ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="#d1495b", lw=2))
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true class")
fig.tight_layout(); fig.savefig("figures/confusion.png", dpi=200); plt.close(fig)

# ---- numbers quoted in the text
diag = np.diag(cmn)
order = np.argsort(diag)[::-1]
print("best classes", [(CLASSES[k], round(diag[k], 1)) for k in order[:3]])
print("worst classes", [(CLASSES[k], round(diag[k], 1)) for k in order[-3:]])
print("top confusion", CLASSES[i], "->", CLASSES[j], int(off[i, j]))
pred_share = cm.sum(0) / cm.sum() * 100
print("most predicted", [(CLASSES[k], round(pred_share[k], 1)) for k in np.argsort(pred_share)[::-1][:3]])
print("ours per-subject mean range", ours.mean(0).min().round(2), ours.mean(0).max().round(2),
      "| zsess_s7 min", (np.array(D["zsess_s7"]["ps"]) * 100).min())
print("fc per-subject mean range", fc.mean(0).min().round(2), fc.mean(0).max().round(2))
print("best epochs", {k: D[k]["best_epoch"] for k in ("fc_none_s42", "zsess_s7")},
      "train/val at best", {k: (round(D[k]["tr"][D[k]["best_epoch"] - 1] * 100, 1), round(D[k]["va"][D[k]["best_epoch"] - 1] * 100, 1)) for k in ("fc_none_s42", "zsess_s7")})
