"""Model selection on VALIDATION data (python -m ksd.evaluate) and scoring helpers for the test sets."""
import json

import numpy as np
import pandas as pd

from . import data as D
from . import infer as I
from . import train as T
import keras

RUNS, REPORTS = T.ROOT / "runs", T.ROOT / "reports"


def load(path):
    return keras.models.load_model(path, compile=False)


def best_threshold(y, p):
    """Threshold with the best balanced accuracy; the middle of the best range is the most stable."""
    grid = np.linspace(0.02, 0.98, 97)
    s = np.array([I.cls_metrics(y, p, t)["balanced_accuracy"] for t in grid])
    ok = np.where(s >= s.max() - 1e-9)[0]
    runs = np.split(ok, np.where(np.diff(ok) > 1)[0] + 1)
    r = max(runs, key=len)
    return float(grid[r[len(r) // 2]])


def seg_scores(model, split="test", thr=None, size=T.SEG_SIZE, root=T.ROOT, cls_model=None, min_heat=0.0):
    """Dice/IoU per annotated image on the original pixel grid. thr=None returns a threshold sweep."""
    df = T.rows(split, root)
    df = df[df.label == 1]
    grid = [thr] if thr is not None else [round(t, 2) for t in np.arange(0.2, 0.81, 0.05)]
    out = []
    for r in df.itertuples():
        g, m = D.read_gray(root / r.image), D.read_gray(root / r.mask)
        p = I.mask_prob(model, g, size)
        for t in grid:
            q = I.clean(p >= t)
            if cls_model is not None and min_heat > 0:
                q = I.supported(q, I.heat_map(cls_model, g), min_heat)
            d, i = I.dice_iou(m, q)
            out.append(dict(image=r.image, patient=r.patient, thr=t, dice=d, iou=i,
                            stone_px=int((m > 0).sum()), pred_px=int(q.sum()), inter=int(((m > 0) & (q > 0)).sum())))
    return pd.DataFrame(out)


def select():
    X, Y, y, _ = T.arrays("val", T.CLS_SIZE)
    X, _, y = T.with_erased(X, Y, y)
    kind = np.r_[["stone"] * 45, ["normal"] * 45, ["erased"] * 45]
    assert (y == (kind == "stone")).all()
    out = {}
    for f in sorted(RUNS.glob("cls_*.keras")):
        p = I.class_probs(load(f), X)
        t = best_threshold(y, p)
        m = I.cls_metrics(y, p, t)
        out[f.stem] = dict(threshold=t, **m, stone_recall=float((p[kind == "stone"] >= t).mean()),
                           normal_recall=float((p[kind == "normal"] < t).mean()),
                           erased_recall=float((p[kind == "erased"] < t).mean()),
                           log_loss=float(-np.mean(np.log(np.clip(np.where(y == 1, p, 1 - p), 1e-6, 1)))))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "val_classifiers.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out).T[["threshold", "balanced_accuracy", "auc", "stone_recall", "normal_recall",
                               "erased_recall", "log_loss"]].astype(float).round(3).to_string())
    return out


def stress(X, seed=9):
    """Much harder copies of the images: strong noise, a dark window and very low resolution."""
    import cv2
    rng, f = np.random.default_rng(seed), X.astype(np.float32)

    def noise(sd, grain):
        out = np.empty_like(f)
        for i in range(len(f)):
            n = rng.normal(0, 1, f[i].shape).astype(np.float32)
            n = cv2.GaussianBlur(n, (0, 0), grain) if grain else n
            out[i] = n / n.std() * sd * (f[i] > 10)
        return out

    u8 = lambda a: np.clip(a, 0, 255).astype(np.uint8)
    small = [cv2.resize(cv2.resize(a, (200, 200), interpolation=cv2.INTER_AREA), a.shape[::-1]) for a in X]
    return {"noise": u8(f + noise(25, 0)), "coarse noise": u8(f + noise(25, .8)), "dark": u8(f * .6),
            "low resolution": np.stack(small), "dark + noise": u8(f * .75 + noise(18, .6))}

def select_stress():
    """Model choice on VALIDATION images only: highest pooled accuracy over clean and stressed copies."""
    X, Y, y, _ = T.arrays("val", T.CLS_SIZE)
    X, _, y = T.with_erased(X, Y, y)
    S = {"clean": X, **stress(X)}
    out = {}
    for f in sorted(RUNS.glob("cls_*.keras")):
        m = load(f)
        P = {k: I.class_probs(m, v) for k, v in S.items()}
        p, yy = np.concatenate(list(P.values())), np.tile(y, len(P))
        t = best_threshold(yy, p)
        out[f.stem] = dict(threshold=t, pooled=I.cls_metrics(yy, p, t)["balanced_accuracy"], auc=I.cls_metrics(yy, p, t)["auc"],
                           **{k: I.cls_metrics(y, v, t)["balanced_accuracy"] for k, v in P.items()})
    (REPORTS / "val_stress.json").write_text(json.dumps(out, indent=1))
    print(pd.DataFrame(out).T.round(3).to_string())
    return out


def test_sets(root=T.ROOT):
    """{name: (512-px crops, labels, dataframe)} - none of these images is used for training or tuning."""
    df = pd.read_csv(root / "data" / "splits.csv", keep_default_na=False)
    un = df[df.split == "unannotated"]
    new = un[un.note == "patient unseen in training"]
    ext = pd.read_csv(root / "data" / "external" / "external.csv", keep_default_na=False)
    parts = {
        "test split": df[df.split == "test"],
        "unannotated + unseen Normals": pd.concat([new, df[df.split == "normal_holdout"]]),
        "unannotated, same patient as train/val": un.drop(new.index),
        "external Iraq, batch 1": ext[ext.source == "iraq"],
        "external Iraq, batch 2": ext[ext.source == "iraq2"],
        "external Philips": ext[ext.source == "roboflow"],
    }
    out = {}
    for n, d in parts.items():
        d = d.reset_index(drop=True)
        X, _ = D.load_arrays([root / p for p in d.image], [""] * len(d), T.CLS_SIZE)
        out[n] = (X, d.label.to_numpy(), d)
    X, Y, y, d = T.arrays("test", T.CLS_SIZE, root)
    pos, rng = np.where(y == 1)[0], np.random.default_rng(1)
    E = np.stack([D.erase_stones(X[j], Y[j], rng) for j in pos])
    out["test stones digitally removed"] = (E, np.zeros(len(E), int), d.iloc[pos].reset_index(drop=True))
    return out


def score_classifier(model, thr, sets):
    res, probs = {}, {}
    for n, (X, y, _) in sets.items():
        probs[n] = I.class_probs(model, X)
        res[n] = I.cls_metrics(y, probs[n], thr)
    return res, probs


def table(res):
    cols = ["n", "accuracy", "sensitivity", "specificity", "precision", "f1", "auc"]
    t = pd.DataFrame({k: {c: v[c] for c in cols} for k, v in res.items()}).T
    for k, v in res.items():                      # one-class sets have only one meaningful rate
        if v["tp"] + v["fn"] == 0:
            t.loc[k, ["sensitivity", "precision", "f1"]] = None
        if v["tn"] + v["fp"] == 0:
            t.loc[k, ["specificity", "precision"]] = None
    return t.astype(float).round(3)


def box_hits(model, thr, root=T.ROOT, cls_model=None, min_heat=0.0):
    """External Philips scans have stone boxes: share of boxes touched by the predicted mask."""
    ext = pd.read_csv(root / "data" / "external" / "external.csv", keep_default_na=False)
    hit = tot = extra = comps = 0
    for r in ext[ext.source == "roboflow"].itertuples():
        g = D.read_gray(root / r.image)
        h, w = g.shape
        m = I.segment(model, g, thr, T.SEG_SIZE, cls_model, min_heat)
        inside = np.zeros_like(m)
        for b in r.boxes_cxcywh.split(";"):
            cx, cy, bw, bh = map(float, b.split())
            s = np.s_[max(0, int((cy - bh / 2) * h) - 1):int((cy + bh / 2) * h) + 2,
                      max(0, int((cx - bw / 2) * w) - 1):int((cx + bw / 2) * w) + 2]
            tot += 1
            hit += bool(m[s].any())
            inside[s] = 1
        import cv2
        n, lab = cv2.connectedComponents(m, connectivity=8)
        comps += n - 1
        extra += sum(not inside[lab == k].any() for k in range(1, n))
    return dict(boxes=tot, boxes_hit=hit / tot, predicted_regions=comps, regions_outside_boxes=extra)


if __name__ == "__main__":
    select()
    select_stress()
