"""
Make the result figures for the project report (docs/figures/*.png).

    python ml/make_figures.py
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "ml" / "results"
OUT = ROOT / "docs" / "figures"
INK, PEN, RULE = "#16233f", "#d33a2c", "#c8d6ee"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#6b7a96", "axes.labelcolor": INK, "xtick.color": "#3a4a6b",
                     "ytick.color": "#3a4a6b", "figure.dpi": 150})


def scoring():
    rep = json.loads((RES / "scoring_metrics.json").read_text())
    f = RES / "scoring_oof_ensemble.npy"
    y, p = (np.load(f)[:2] if f.exists() else np.load(RES / "scoring_oof_predictions.npy")[:2])

    fig, ax = plt.subplots(figsize=(5, 4.4))
    jitter = np.random.default_rng(0).normal(0, 0.012, len(y))
    ax.scatter(y + jitter, p, s=6, alpha=0.35, color=INK, linewidths=0)
    for lv in np.unique(np.round(y, 2)):
        m = np.abs(y - lv) < 1e-6
        if m.sum() > 15:
            ax.plot([lv - 0.03, lv + 0.03], [np.median(p[m])] * 2, color=PEN, lw=2.5)
    ax.plot([0, 1], [0, 1], ls="--", color="#9aa7c0", lw=1)
    ax.set(xlabel="Human score (normalised)", ylabel="Predicted score", xlim=(-0.05, 1.05), ylim=(-0.05, 1.05),
           title="Predicted vs human scores\n(out-of-fold, unseen questions; red = median)")
    fig.tight_layout(); fig.savefig(OUT / "scoring_scatter.png"); plt.close(fig)

    bands = lambda v: np.digitize(v, [0.4, 0.8])  # noqa: E731
    cm = np.zeros((3, 3), int)
    for a, b in zip(bands(y), bands(np.clip(p, 0, 1))):
        cm[a, b] += 1
    fig, ax = plt.subplots(figsize=(4.4, 3.9))
    ax.imshow(cm / cm.sum(1, keepdims=True), cmap="Blues", vmin=0, vmax=1)
    labels = ["Incorrect", "Partial", "Correct"]
    ax.set(xticks=range(3), yticks=range(3), xticklabels=labels, yticklabels=labels,
           xlabel="Predicted band", ylabel="Human band", title="Grade-band confusion matrix")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm[i].sum() * 0.5 else INK)
    fig.tight_layout(); fig.savefig(OUT / "scoring_confusion.png"); plt.close(fig)

    models = {k: v["clean"]["pearson"] for k, v in rep["models"].items()}
    names = sorted(models, key=models.get)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.barh(names, [models[n] for n in names], color=[PEN if n == names[-1] else INK for n in names])
    for i, n in enumerate(names):
        ax.text(models[n] + 0.005, i, f"{models[n]:.3f}", va="center", fontsize=9)
    ax.set(xlabel="Pearson r with human grades (5-fold, grouped by question)", xlim=(0, max(models.values()) + 0.1),
           title="Scoring model comparison")
    fig.tight_layout(); fig.savefig(OUT / "scoring_models.png"); plt.close(fig)


def ocr():
    f = RES / "ocr_metrics.json"
    if not f.exists():
        return
    rep = json.loads(f.read_text())
    h = rep["history"]
    ep = [x["epoch"] for x in h]
    fig, ax1 = plt.subplots(figsize=(5.6, 3.6))
    ax1.plot(ep, [x["loss"] for x in h], marker="o", color=INK, label="Training CTC loss")
    ax1.set(xlabel="Epoch", ylabel="CTC loss")
    ax2 = ax1.twinx()
    ax2.plot(ep, [100 * x["cer"] for x in h], marker="s", color=PEN, label="Validation CER %")
    ax2.set_ylabel("Character error rate (%)", color=PEN)
    ax2.spines["right"].set_visible(True)
    ax1.set_title("CRNN handwriting recogniser training")
    fig.legend(loc="upper right", bbox_to_anchor=(0.88, 0.85), frameon=False)
    fig.tight_layout(); fig.savefig(OUT / "ocr_training.png"); plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    scoring(); ocr()
    print("figures written to", OUT)
