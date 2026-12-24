"""Training entry points. Only rows with split 'train' and 'val' are ever loaded here.

    python -m ksd.train cls baseline
    python -m ksd.train cls gap EfficientNetV2B0
    python -m ksd.train cls guided DenseNet121
    python -m ksd.train seg EfficientNetV2B0
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
import keras
import numpy as np
import pandas as pd

from . import data as D
from . import models as M

ROOT = Path(__file__).resolve().parents[1]
CLS_SIZE, SEG_SIZE = 512, 1024


def rows(split, root=ROOT):
    df = pd.read_csv(root / "data" / "splits.csv", keep_default_na=False)
    return df[df.split == split].reset_index(drop=True)


def arrays(split, size, root=ROOT, normal_step=1):
    df = rows(split, root)
    if normal_step > 1:                           # segmentation needs only some empty-mask Normals
        keep = (df.label == 1) | (df.groupby("label").cumcount() % normal_step == 0)
        df = df[keep].reset_index(drop=True)
    X, Y = D.load_arrays([root / p for p in df.image], [root / m if m else "" for m in df["mask"]], size)
    return X, Y, df.label.to_numpy(), df


def with_erased(X, Y, y):
    """Append every stone image with its stones removed (label Normal): the contrast-shortcut check."""
    rng, pos = np.random.default_rng(0), np.where(y == 1)[0]
    E = np.stack([D.erase_stones(X[j], Y[j], rng) for j in pos])
    return np.concatenate([X, E]), np.concatenate([Y, np.zeros_like(Y[pos])]), np.concatenate([y, 0 * y[pos]])


def fit(model, tr, va, loss, monitor, mode, lr, epochs, out, metrics=None, patience=12, verbose=2):
    for layer in model.layers:                    # small batches: keep ImageNet batch statistics
        if isinstance(layer, keras.layers.BatchNormalization) and layer.name.startswith(("block", "stem", "top", "conv", "pool", "bn")):
            layer.trainable = False
    total = epochs * len(tr)
    sched = keras.optimizers.schedules.CosineDecay(lr * 0.05, total, alpha=0.02, warmup_target=lr,
                                                   warmup_steps=max(1, total // 20))
    model.compile(optimizer=keras.optimizers.AdamW(sched, weight_decay=1e-3, clipnorm=1.0), loss=loss, metrics=metrics)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    t = time.time()
    h = model.fit(tr, validation_data=va, epochs=epochs, verbose=verbose, callbacks=[
        keras.callbacks.ModelCheckpoint(out, monitor=monitor, mode=mode, save_best_only=True),
        keras.callbacks.EarlyStopping(monitor=monitor, mode=mode, patience=patience)])
    hist = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    hist["seconds"] = time.time() - t
    Path(str(out).replace(".keras", ".history.json")).write_text(json.dumps(hist))
    return hist


def train_classifier(kind, name=None, epochs=40, batch=8, out=None, root=ROOT, verbose=2, seed=0, counterfactual=True):
    keras.utils.set_random_seed(seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    X, Y, y, _ = arrays("train", CLS_SIZE, root)
    Xv, Yv, yv = with_erased(*arrays("val", CLS_SIZE, root)[:3])
    out = out or root / "runs" / f"cls_{kind}{'_' + name if name else ''}.keras"
    opt = dict(workers=4, max_queue_size=12, counterfactual=counterfactual)
    if kind == "guided":
        m = M.guided_classifier(name, CLS_SIZE)
        s = CLS_SIZE // m.output["heat"].shape[1]
        tr = D.Batches(X, Y, y, batch, "guided", True, heat_stride=s, seed=seed, **opt)
        va = D.Batches(Xv, Yv, yv, batch, "guided", False, heat_stride=s)
        return m, fit(m, tr, va, {"label": "binary_crossentropy", "heat": M.focal_heat}, "val_label_loss", "min",
                      3e-4, epochs, out, {"label": ["accuracy", keras.metrics.AUC(name="auc")]}, verbose=verbose)
    m = M.baseline_cnn(CLS_SIZE) if kind == "baseline" else M.plain_classifier(name, CLS_SIZE)
    tr = D.Batches(X, Y, y, batch, "cls", True, seed=seed, **opt)
    va = D.Batches(Xv, Yv, yv, batch, "cls", False)
    return m, fit(m, tr, va, "binary_crossentropy", "val_loss", "min", 1e-3 if kind == "baseline" else 2e-4,
                  epochs, out, ["accuracy", keras.metrics.AUC(name="auc")], verbose=verbose)


def train_segmenter(name="EfficientNetV2B0", epochs=45, batch=6, patch=512, out=None, root=ROOT, verbose=2, seed=0,
                    normal_step=4, centre=0.7):
    """centre = share of patches centred on a stone; the rest shows other anatomy (bowel, pelvis, bone)."""
    keras.utils.set_random_seed(seed)
    keras.mixed_precision.set_global_policy("mixed_float16")
    X, Y, y, _ = arrays("train", SEG_SIZE, root, normal_step=normal_step)
    Xv, Yv, yv, _ = arrays("val", SEG_SIZE, root, normal_step=45)
    m = M.unet(name)
    tr = D.Batches(X, Y, y, batch, "seg", True, patch=patch, steps=60, seed=seed, centre=centre, workers=4, max_queue_size=8)
    va = D.Batches(Xv[yv == 1], Yv[yv == 1], yv[yv == 1], 1, "seg", False)
    out = out or root / "runs" / f"seg_{name}.keras"
    return m, fit(m, tr, va, M.dice_bce, "val_soft_dice", "max", 1e-3 if name == "scratch" else 5e-4, epochs, out,
                  [M.soft_dice], patience=epochs, verbose=verbose)   # the last, low-rate epochs matter most


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "cls":
        shortcut = "--no-counterfactual" in a            # demonstrates what conventional training learns
        a = [q for q in a if not q.startswith("--")]
        name = a[2] if len(a) > 2 else None
        dst = ROOT / "runs" / f"cls_{a[1]}_{name}_nocf.keras" if shortcut else None
        _, h = train_classifier(a[1], name, out=dst, counterfactual=not shortcut)
        k = "val_label_loss" if a[1] == "guided" else "val_loss"
        print("best", k, min(h[k]), "at epoch", int(np.argmin(h[k])) + 1)
    else:
        _, h = train_segmenter(a[1] if len(a) > 1 else "EfficientNetV2B0")
        print("best val_soft_dice", max(h["val_soft_dice"]), "at epoch", int(np.argmax(h["val_soft_dice"])) + 1)
