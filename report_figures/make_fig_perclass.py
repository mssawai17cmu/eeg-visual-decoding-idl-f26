"""Per-class (class-aware) MAP: Task 2A CLIP image->caption, and Task 2B with frozen CLIP vs LoRA (mean of 3 seeds)."""
import ast
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = {}
for line in open("task2_metrics.txt"):
    tag, run, d = line.split(" ", 2)
    if tag == "P":
        P[run] = ast.literal_eval(d)
INK, MUTED, BASE, OURS, LIGHT = "#1f2040", "#4a4e6e", "#474b6e", "#6c63ff", "#b9b5ff"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#8a8db0", "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
cls = sorted(P["ft_lora8"], key=lambda c: P["ft_lora8"][c])
y = np.arange(len(cls))
fig, axes = plt.subplots(1, 2, figsize=(8.2, 4.6), sharey=True)
axes[0].barh(y, [P["clip2a"][c] for c in cls], color=BASE, height=0.75)
axes[0].set_title("2A: CLIP image → caption", fontsize=10, color=INK)
h = 0.4
axes[1].barh(y - h / 2, [P["ft_frozen"][c] for c in cls], color=LIGHT, height=h, label="frozen CLIP")
axes[1].barh(y + h / 2, [P["ft_lora8"][c] for c in cls], color=OURS, height=h, label="LoRA")
axes[1].axvline(0.05, ls="--", color="#9a9cb8", lw=1.2, label="chance ≈ 0.05")
axes[1].set_title("2B: EEG → caption (mean of 3 seeds)", fontsize=10, color=INK)
axes[1].legend(frameon=False, fontsize=8, loc="lower right")
for ax in axes:
    ax.set_xlabel("class-aware MAP"); ax.set_ylim(-0.7, len(cls) - 0.3)
axes[0].set_yticks(y, cls)
fig.tight_layout(); fig.savefig("figures/perclass_map.png", dpi=200)
d = {c: round(P["ft_lora8"][c] - P["ft_frozen"][c], 3) for c in cls}
print("lora-frozen", sorted(d.items(), key=lambda x: -x[1])[:4], sorted(d.items(), key=lambda x: x[1])[:3])
print("lora top", [(c, P['ft_lora8'][c]) for c in cls[-3:]], "bottom", [(c, P['ft_lora8'][c]) for c in cls[:3]])
print("2A bottom", sorted(P['clip2a'].items(), key=lambda x: x[1])[:3])
