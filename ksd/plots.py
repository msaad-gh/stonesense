"""Figures for the report and the notebook."""
import json

import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA, INK, MUTED, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"figure.facecolor": "white", "axes.facecolor": "white", "axes.edgecolor": GRID, "font.size": 10,
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
                     "axes.titlecolor": INK, "axes.titlesize": 11, "axes.titlelocation": "left", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 2})


def curves(files, out=None):
    """files = [(title, history json, train key, val key), ...]"""
    fig, ax = plt.subplots(1, len(files), figsize=(4.6 * len(files), 3.4), squeeze=False)
    for a, (title, f, k, v) in zip(ax[0], files):
        h = json.loads(open(f).read())
        x = np.arange(1, len(h[k]) + 1)
        a.plot(x, h[k], color=BLUE, label="training")
        a.plot(x, h[v], color=ORANGE, label="validation")
        a.set(title=title, xlabel="epoch")
        a.legend()
    return _done(fig, out)


def confusion(items, out=None):
    """items = [(title, metrics dict), ...]"""
    fig, ax = plt.subplots(1, len(items), figsize=(3.3 * len(items), 3.3), squeeze=False)
    for a, (title, m) in zip(ax[0], items):
        c = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        r = c / np.maximum(c.sum(1, keepdims=True), 1)
        a.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                a.text(j, i, f"{c[i, j]}\n{r[i, j]:.0%}", ha="center", va="center", color="white" if r[i, j] > .55 else INK)
        a.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Normal", "Stone"], yticklabels=["Normal", "Stone"],
              xlabel="predicted", ylabel="actual", title=f"{title}\naccuracy {m['accuracy']:.1%}")
        a.grid(False)
    return _done(fig, out)


def roc(items, out=None):
    """items = [(name, y, p), ...], at most three curves."""
    from sklearn.metrics import roc_auc_score, roc_curve
    fig, a = plt.subplots(figsize=(4.6, 4.2))
    for (n, y, p), c in zip(items, (BLUE, ORANGE, AQUA)):
        f, t, _ = roc_curve(y, p)
        a.plot(f, t, color=c, label=f"{n} (AUC {roc_auc_score(y, p):.3f})")
    a.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    a.set(xlabel="false alarm rate (1 - specificity)", ylabel="stones found (sensitivity)", title="ROC curves",
          xlim=(-.02, 1.02), ylim=(-.02, 1.02))
    a.legend(loc="lower right")
    return _done(fig, out)


def compare(names, sets, out=None):
    """Dot plot. sets = [(label, [accuracy per model]), ...], at most three."""
    fig, a = plt.subplots(figsize=(8, 0.55 * len(names) + 1.7))
    y = np.arange(len(names))[::-1]
    for (lab, v), c, mk in zip(sets, (BLUE, ORANGE, AQUA), "osD"):
        a.plot(v, y, mk, color=c, ms=9, mec="white", mew=1.5, label=lab)
    a.axvline(.5, color=MUTED, lw=1, ls=":")
    a.set(yticks=y, yticklabels=names, xlim=(.3, 1.02), xlabel="accuracy (50% = guessing)")
    a.xaxis.set_major_formatter(plt.FuncFormatter(lambda t, _: f"{t:.0%}"))
    a.legend(loc="lower center", bbox_to_anchor=(.45, 1), ncol=3)
    return _done(fig, out)


def dice_by_size(df, out=None):
    fig, a = plt.subplots(figsize=(6.4, 3.8))
    a.scatter(df.stone_px, df.dice, s=55, color=BLUE, edgecolor="white", linewidth=1)
    a.axhline(df.dice.mean(), color=ORANGE, lw=1.5)
    a.text(df.stone_px.max(), df.dice.mean() - .02, f"mean {df.dice.mean():.3f}", ha="right", va="top")
    a.set(xscale="log", ylim=(-.03, 1.03), xlabel="annotated stone area in the image (pixels, log scale)", ylabel="Dice",
          title="Segmentation quality per test image")
    return _done(fig, out)


def gallery(cells, cols=5, out=None, size=2.6):
    """cells = [(RGB image, caption), ...]"""
    rows = -(-len(cells) // cols)
    fig, ax = plt.subplots(rows, cols, figsize=(size * cols, (size + .35) * rows), squeeze=False)
    for a in ax.ravel():
        a.axis("off")
    for a, (im, cap) in zip(ax.ravel(), cells):
        a.imshow(im, cmap="gray", vmin=0, vmax=255)
        a.set_title(cap, fontsize=8.5)
    return _done(fig, out)


def _done(fig, out):
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=140)
        plt.close(fig)
    return fig
