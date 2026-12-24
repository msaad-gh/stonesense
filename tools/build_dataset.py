"""How data/ was built (already done; kept for transparency).

python tools/build_dataset.py <kidney_stone_dataset folder> <kaggle Normal folder> <out data folder>

Slices are grouped by PATIENT before splitting. A scan series is a run of file numbers whose neighbouring
images correlate > 0.9; each axial series is joined with the coronal/sagittal series of the same person
(PATIENTS below, checked by eye and by similarity). Ambiguous series were merged, which is the safe side.
"""
import csv
import re
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

SRC, NORMAL, OUT = map(Path, sys.argv[1:4])
num = lambda p: int(re.search(r"\((\d+)\)", p.name).group(1))

# stone series (index in file-number order) that belong to one patient
PATIENTS = dict(A=[3, 4, 19, 26, 28], B=[24, 25, 27, 29], C=[20, 21, 22, 23, 30, 31], D=[32, 33], E=[34, 35],
                F=[36, 37, 38, 39, 40], G=[41, 42], H=[43, 44], I=[45, 46], J=[47, 48], K=[49, 50, 51, 52, 53],
                L=[54, 55], M=[56, 57], N=[58, 59], O=[60, 61], P=[62, 63], Q=[64, 65], R=[66, 67, 14],
                S=[0, 1, 2, 68, 69, 70, 71], T=[5, 6, 7], U=[8, 9], V=[10, 11, 12, 13], W=[15, 16], X=[17, 18])
# These patients own 213 of the 260 unannotated slices, so holding them out keeps `unannotated` unseen.
TEST_STONE = list("AOPVEW")


def read(p):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), 0)


def features(files):
    F = np.stack([cv2.resize(read(p), (96, 96), interpolation=cv2.INTER_AREA).astype(np.float32).ravel() for p in files])
    F -= F.mean(1, keepdims=True)
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)


def series(files, F):
    cut = np.where((F[:-1] * F[1:]).sum(1) < 0.9)[0] + 1
    return np.split(np.arange(len(files)), cut)


rng = np.random.default_rng(42)
rows = []

# ---------------------------------------------------------------- stones
stone = sorted([*(SRC / "images").iterdir(), *(SRC / "unannotated").iterdir()], key=num)
Fs = features(stone)
S = series(stone, Fs)
assert len(S) == 72 and sorted(sum(PATIENTS.values(), [])) == list(range(72))
owner = {s: g for g, ss in PATIENTS.items() for s in ss}
group = [None] * len(stone)
for k, idx in enumerate(S):
    for i in idx:
        group[i] = owner[k]
n_ann = {g: sum(p.parent.name == "images" and q == g for p, q in zip(stone, group)) for g in PATIENTS}
rest = [g for g in PATIENTS if g not in TEST_STONE]
while True:                                       # random patients that add up to exactly 15 %
    val = list(rng.permutation(rest)[:rng.integers(4, 7)])
    if sum(n_ann[g] for g in val) == 45:
        break
where = {g: "test" if g in TEST_STONE else "val" if g in val else "train" for g in PATIENTS}
for p, g in zip(stone, group):
    if p.parent.name == "images":
        rows.append([p, SRC / "masks" / (p.stem + ".png"), 1, where[g], "stone_" + g, ""])
    else:
        note = "patient unseen in training" if where[g] == "test" else f"same patient as {where[g]}"
        rows.append([p, None, 1, "unannotated", "stone_" + g, note])

# ---------------------------------------------------------------- normals (empty masks)
normal = sorted(NORMAL.glob("*.jpg"), key=num)
Fn = features(normal)
people, last_cor = [], True
for idx in series(normal, Fn):                    # axial run + following coronal run = one patient
    h, w = read(normal[idx[0]]).shape
    if h == w and last_cor:
        people.append([])
    people[-1].append(idx)
    last_cor = h != w
order = rng.permutation(len(people))
nt = round(0.15 * len(people))
nsplit = {int(g): "test" if k < nt else "val" if k < 2 * nt else "train" for k, g in enumerate(order)}
want = dict(train=420, val=45, test=45)
for sp, total in want.items():
    ss = [(g, idx) for g in range(len(people)) if nsplit[g] == sp for idx in people[g]]
    for k, (g, idx) in enumerate(ss):             # evenly spaced slices, equal share per series
        q = total // len(ss) + (k < total % len(ss))
        take = np.unique(np.linspace(0, len(idx) - 1, q + 2).round().astype(int)[1:-1])
        rows += [[normal[idx[i]], None, 0, sp, f"normal_{g:02d}", ""] for i in take]
        if sp == "test":                          # more unseen Normals to pair with `unannotated`
            left = np.setdiff1d(np.arange(len(idx)), take)
            more = left[np.linspace(0, len(left) - 1, 213 // len(ss) + (k < 213 % len(ss))).round().astype(int)]
            rows += [[normal[idx[i]], None, 0, "normal_holdout", f"normal_{g:02d}", ""] for i in more]

# ---------------------------------------------------------------- write
out = []
for p, m, y, sp, g, note in rows:
    d = OUT / sp
    (d / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy2(p, d / "images" / p.name)
    mp = ""
    if sp in ("train", "val", "test"):
        (d / "masks").mkdir(exist_ok=True)
        a = (read(m) > 0).astype(np.uint8) if m else np.zeros(read(p).shape, np.uint8)
        assert a.shape == read(p).shape
        cv2.imencode(".png", a)[1].tofile(str(d / "masks" / (p.stem + ".png")))
        mp = f"data/{sp}/masks/{p.stem}.png"
    out.append([f"data/{sp}/images/{p.name}", mp, y, sp, g, note])
with open(OUT / "splits.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["image", "mask", "label", "split", "patient", "note"])
    w.writerows(out)

# ---------------------------------------------------------------- leakage audit
where_is = {}
for r in out:
    where_is.setdefault(r[4], set()).add(r[3])
bad = {g: s for g, s in where_is.items() if len(s & {"train", "val", "test"}) > 1}
F = {p: f for p, f in zip([*stone, *normal], [*Fs, *Fn])}
pick = lambda *sp: np.stack([F[r[0]] for r in rows if r[3] in sp])
print("patients in more than one split:", bad or "none")
print("val stone patients:", val, "| normal patients:", len(people), nsplit)
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    C = pick(a) @ pick(b).T
    print(f"highest image similarity {a} vs {b}: {C.max():.4f}")
from collections import Counter
print(Counter((r[3], r[2]) for r in rows))
print("unannotated:", Counter(r[5] for r in rows if r[3] == "unannotated"))
print({sp: len({r[4] for r in rows if r[3] == sp}) for sp in ("train", "val", "test", "normal_holdout", "unannotated")}, "patients per split")
