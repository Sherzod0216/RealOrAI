"""
Figures for the paper and slides (paper/figures/).

  conditions.png  one real and one AI picture under each Telegram condition (tools/telegram_sim.py)
  accuracy.png    accuracy and AUC of detector A (clean-only) and B (Telegram-aware) per test condition (results.json)

Usage: python tools/make_figures.py REAL_IMAGE AI_IMAGE
"""
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from telegram_sim import CONDITIONS, apply  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
LABELS = {"clean": "clean", "tg_photo": "Telegram photo", "tg_forward": "forwarded", "screenshot": "screenshot"}
plt.rcParams.update({"font.family": "serif", "font.size": 9})


def conditions(real_path, ai_path):
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.4))
    for row, (name, path) in enumerate([("real (MS COCO)", real_path), ("AI (SD 3)", ai_path)]):
        img = Image.open(path).convert("RGB")
        for col, cond in enumerate(CONDITIONS):
            out = apply(img, cond, seed=7)
            ax = axes[row, col]
            ax.imshow(out)
            ax.set_xticks([]); ax.set_yticks([])
            ax.set_xlabel(f"{out.width}×{out.height}", fontsize=7)
            if row == 0:
                ax.set_title(LABELS[cond])
            if col == 0:
                ax.set_ylabel(name)
    fig.tight_layout()
    fig.savefig(OUT / "conditions.png", dpi=200)


def accuracy():
    res = json.load(open(ROOT / "results.json"))
    a, b = res["A clean-only"], res["B Telegram-aware"]
    x = range(len(CONDITIONS))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, metric, title in [(axes[0], "acc", "Accuracy"), (axes[1], "auc", "ROC AUC")]:
        ra = ax.bar([i - 0.2 for i in x], [a[c][metric] for c in CONDITIONS], 0.38, label="A: clean-only", color="#9aa5b1")
        rb = ax.bar([i + 0.2 for i in x], [b[c][metric] for c in CONDITIONS], 0.38, label="B: Telegram-aware", color="#2f6db5")
        for bars in (ra, rb):
            ax.bar_label(bars, fmt="%.2f", fontsize=6.5, padding=1)
        ax.set_xticks(list(x), [LABELS[c].replace(" ", "\n") for c in CONDITIONS])
        ax.set_ylim(0.5, 1.04)
        ax.set_title(title)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "accuracy.png", dpi=200)


if __name__ == "__main__":
    conditions(sys.argv[1], sys.argv[2])
    accuracy()
    print("saved to", OUT)
