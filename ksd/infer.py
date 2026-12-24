"""Prediction pipeline and metrics, shared by the notebook, the app and the tests."""
import json
import os
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("KERAS_BACKEND", "torch")
import cv2
import keras
import numpy as np

from . import data as D

ROOT = Path(__file__).resolve().parents[1]


def class_probs(model, X, batch=8, tta=True):
    """Stone probability per 512-px crop (mean of the image and its mirror image)."""
    def run(x):
        p = model.predict(x, batch_size=batch, verbose=0)
        return (p["label"] if isinstance(p, dict) else p)[:, 0].astype(float)
    x = np.stack([D.as_input(a) for a in X])
    return (run(x) + run(x[:, :, ::-1].copy())) / 2 if tta else run(x)


def mask_prob(model, gray, size=1024, tta=True):
    """Stone probability per pixel, on the ORIGINAL image grid."""
    img, _, g = D.crop_square(gray, size)
    x = D.as_input(img)[None]
    p = model.predict(x, verbose=0)[0, ..., 0]
    if tta:
        p = (p + model.predict(x[:, :, ::-1].copy(), verbose=0)[0, :, ::-1, 0]) / 2
    return D.uncrop(p, g)


def clean(mask, min_px=2):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.r_[False, st[1:, 4] >= min_px]
    return keep[lab].astype(np.uint8)


def heat_map(cls_model, gray, size=512):
    """Classifier heat map on the original image grid (mean of image and mirror image)."""
    img, _, g = D.crop_square(gray, size)
    x = D.as_input(img)
    h = cls_model.predict(np.stack([x, x[:, ::-1]]), verbose=0)["heat"][..., 0]
    h = (h[0] + h[1][:, ::-1]) / 2
    h = cv2.resize(h, (size, size), interpolation=cv2.INTER_NEAREST)
    return uncrop_nearest(h, g)


def uncrop_nearest(h, g):
    s, out = g["side"], np.zeros(g["shape"], np.float32)
    p = cv2.resize(h.astype(np.float32), (s, s), interpolation=cv2.INTER_NEAREST)
    out[g["y0"]:g["y0"] + g["ch"], g["x0"]:g["x0"] + g["cw"]] = p[g["py"]:g["py"] + g["ch"], g["px"]:g["px"] + g["cw"]]
    return out


def supported(mask, heat, min_heat):
    """Keep only segmented regions where the classifier also sees a stone (within one heat-map cell)."""
    k = max(3, 2 * round(max(mask.shape) / 64) + 1)
    near = cv2.dilate(heat, np.ones((k, k), np.uint8))
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    keep = np.r_[False, [near[lab == i].max() >= min_heat for i in range(1, n)]].astype(bool)
    return keep[lab].astype(np.uint8)


def segment(seg_model, gray, thr, size=1024, cls_model=None, min_heat=0.0, cls_size=512):
    """Final stone mask: U-Net regions that the classifier's heat map also supports."""
    m = clean(mask_prob(seg_model, gray, size) >= thr)
    if cls_model is not None and min_heat > 0 and m.any():
        m = supported(m, heat_map(cls_model, gray, cls_size), min_heat)
    return m


def dice_iou(t, p):
    t, p = t > 0, p > 0
    i, a, b = np.logical_and(t, p).sum(), t.sum(), p.sum()
    if a + b == 0:
        return 1.0, 1.0
    return float(2 * i / (a + b)), float(i / (a + b - i))


def cls_metrics(y, p, thr):
    from sklearn.metrics import roc_auc_score
    y, h = np.asarray(y).astype(int), (np.asarray(p) >= thr).astype(int)
    tp, tn = int(((h == 1) & (y == 1)).sum()), int(((h == 0) & (y == 0)).sum())
    fp, fn = int(((h == 1) & (y == 0)).sum()), int(((h == 0) & (y == 1)).sum())
    sens, spec = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)
    return dict(n=len(y), accuracy=(tp + tn) / len(y), balanced_accuracy=(sens + spec) / 2, sensitivity=sens,
                specificity=spec, precision=prec, f1=2 * tp / max(2 * tp + fp + fn, 1),
                auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None, tp=tp, tn=tn, fp=fp, fn=fn)


def overlay(gray, mask, color=(255, 40, 40)):
    rgb = np.repeat(gray[..., None], 3, 2)
    k = max(1, round(max(gray.shape) / 512))
    ring = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2 * k) - \
        cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=k)
    rgb[mask > 0] = (0.45 * rgb[mask > 0] + 0.55 * np.array(color)).astype(np.uint8)
    rgb[ring > 0] = (255, 220, 0)
    return rgb


def load_model(path):
    """Without a GPU the network runs in full precision: same results, about 9 times faster than half precision."""
    import torch
    if torch.cuda.is_available():
        return keras.models.load_model(path, compile=False)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as z:
        config = z.read("config.json").decode().replace("mixed_float16", "float32").replace('"float16"', '"float32"')
        model = keras.models.model_from_json(config)
        model.load_weights(z.extract("model.weights.h5", tmp))
    return model


class StonePipeline:
    """Classifier first; the U-Net runs only when the classifier says Stone."""

    def __init__(self, root=ROOT):
        root = Path(root)
        self.cfg = json.loads((root / "models" / "config.json").read_text())
        self.cls = load_model(root / "models" / "stone_classifier.keras")
        self.seg = load_model(root / "models" / "stone_segmenter.keras")

    def mask(self, gray):
        c = self.cfg
        return segment(self.seg, gray, c["seg_threshold"], c["seg_size"], self.cls, c["min_heat"], c["cls_size"])

    def predict(self, image):
        gray = D.to_gray(image)
        crop, _, _ = D.crop_square(gray, self.cfg["cls_size"])
        p = float(class_probs(self.cls, crop[None])[0])
        stone = p >= self.cfg["cls_threshold"]
        m = np.zeros(gray.shape, np.uint8)
        if stone:
            m = self.mask(gray)
        n = cv2.connectedComponents(m, connectivity=8)[0] - 1
        return dict(label="Stone" if stone else "Normal", prob=p, mask=m, stones=n,
                    area_px=int(m.sum()), overlay=overlay(gray, m) if stone else np.repeat(gray[..., None], 3, 2))
