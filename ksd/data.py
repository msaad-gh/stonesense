"""Loading, geometry, synchronized augmentation and batch generators."""
from pathlib import Path

import cv2
import keras
import numpy as np


def read_gray(path):
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image: {path}")
    return img


def to_gray(arr):
    """Accept any array a UI may hand over (gray, RGB, RGBA; uint8 or not)."""
    arr = np.asarray(arr)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
        arr = ((arr - arr.min()) / max(float(np.ptp(arr)), 1e-6) * 255).astype(np.uint8)
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[2] == 1 else cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2GRAY)
    return arr


def body_box(gray, margin=0.02):
    """Bounding box (x0, y0, x1, y1) of the patient, ignoring table and small text."""
    h, w = gray.shape
    b = (gray > 25).astype(np.uint8)
    k = max(3, int(round(min(h, w) / 100)))
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(b)
    if n < 2:
        return 0, 0, w, h
    x, y, bw, bh, area = st[1 + int(np.argmax(st[1:, 4]))]
    if area < 0.05 * h * w:                      # nothing convincing: keep the full frame
        return 0, 0, w, h
    m = int(margin * max(bw, bh))
    return max(0, x - m), max(0, y - m), min(w, x + bw + m), min(h, y + bh + m)


def crop_square(gray, size, mask=None):
    """Body crop -> square pad -> resize. Returns (image, mask or None, geometry)."""
    x0, y0, x1, y1 = body_box(gray)
    cw, ch = x1 - x0, y1 - y0
    side = max(cw, ch)
    px, py = (side - cw) // 2, (side - ch) // 2

    def place(a, interp):
        c = np.zeros((side, side), a.dtype)
        c[py:py + ch, px:px + cw] = a[y0:y1, x0:x1]
        return cv2.resize(c, (size, size), interpolation=interp)

    img = place(gray, cv2.INTER_AREA if side > size else cv2.INTER_CUBIC)
    m = None
    if mask is not None:                          # area/linear resize then 0.5 = sub-pixel accurate
        soft = place((mask > 0).astype(np.float32), cv2.INTER_AREA if side > size else cv2.INTER_LINEAR)
        m = (soft >= 0.5).astype(np.uint8)
        if mask.any() and not m.any():            # never lose a tiny stone while downsizing
            m = (soft >= soft.max() * 0.5).astype(np.uint8)
    return img, m, dict(x0=x0, y0=y0, cw=cw, ch=ch, side=side, px=px, py=py, shape=gray.shape)


def uncrop(prob, g):
    """Map a square probability map back onto the original image grid."""
    s = g["side"]
    p = cv2.resize(prob.astype(np.float32), (s, s),
                   interpolation=cv2.INTER_AREA if prob.shape[0] > s else cv2.INTER_LINEAR)
    out = np.zeros(g["shape"], np.float32)
    out[g["y0"]:g["y0"] + g["ch"], g["x0"]:g["x0"] + g["cw"]] = \
        p[g["py"]:g["py"] + g["ch"], g["px"]:g["px"] + g["cw"]]
    return out


def augment(img, mask, rng, strong=True):
    """One random transform applied identically to image and mask (rotation, flips, scale),
    then intensity changes on the image only."""
    h, w = img.shape
    if rng.random() < 0.5:
        img, mask = img[:, ::-1], mask[:, ::-1]
    if rng.random() < 0.2:
        img, mask = img[::-1], mask[::-1]
    if rng.random() < 0.8:
        M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-20, 20), rng.uniform(0.85, 1.2))
        M[:, 2] += rng.uniform(-0.05, 0.05, 2) * (w, h)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), flags=cv2.INTER_LINEAR)
        mask = (cv2.warpAffine(np.ascontiguousarray(mask).astype(np.float32), M, (w, h),
                               flags=cv2.INTER_LINEAR) >= 0.5).astype(np.uint8)
    img = np.ascontiguousarray(img).astype(np.float32)
    if strong:
        # CT exports differ in window level/width, so vary offset, gain and gamma
        img = np.clip(img * rng.uniform(0.8, 1.2) + rng.uniform(-18, 18), 0, 255)
        img = 255 * (img / 255) ** rng.uniform(0.8, 1.25)
        if rng.random() < 0.3:
            img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 0.9))
        if rng.random() < 0.2:                    # low-resolution export
            s = rng.uniform(0.45, 0.9)
            img = cv2.resize(cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (w, h))
        if rng.random() < 0.5:                    # low-dose noise, fine or coarse grained
            n = rng.normal(0, 1, img.shape).astype(np.float32)
            if rng.random() < 0.5:
                n = cv2.GaussianBlur(n, (0, 0), rng.uniform(0.5, 1.2))
            img = img + n / n.std() * rng.uniform(1, 22) * (img > 8)
    return np.clip(img, 0, 255), np.ascontiguousarray(mask)


def as_input(img):
    """uint8/float gray -> float32 HxWx1 in [0, 1]. ImageNet scaling happens inside the model."""
    return (np.asarray(img, np.float32) / 255.0)[..., None]


# ---------------------------------------------------------------- counterfactual images (training only)
# In the source dataset every Normal scan is contrast-enhanced and the Stone scans are not. Without these
# pairs a classifier can score ~100 % by recognising contrast dye instead of stones.
def _fill(img, region, rng):
    """Replace `region` with surrounding tissue plus matching noise."""
    out, s = img.copy(), max(1, img.shape[0] // 512)
    n, lab, st, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), connectivity=8)
    for k in range(1, n):
        x, y, w, h = st[k, :4]
        p = 12 * s
        sl = np.s_[max(0, y - p):y + h + p, max(0, x - p):x + w + p]
        hole = (lab[sl] == k).astype(np.uint8)
        part = out[sl]
        ring = cv2.dilate(hole, np.ones((3, 3), np.uint8), iterations=4 * s) - hole
        sd = float((part.astype(np.float32) - cv2.GaussianBlur(part, (0, 0), 1.5 * s))[ring > 0].std()) if ring.any() else 0
        f = cv2.inpaint(part, hole, 3 * s, cv2.INPAINT_TELEA).astype(np.float32)
        noise = cv2.GaussianBlur(rng.normal(0, 1, part.shape).astype(np.float32), (0, 0), 0.6 * s)
        f += noise / (noise.std() + 1e-6) * sd
        out[sl] = np.where(hole > 0, np.clip(f, 0, 255), part).astype(np.uint8)
    return out


def erase_stones(img, mask, rng):
    """Stone scan -> the same scan without stones (label Normal)."""
    s = max(1, img.shape[0] // 512)
    return _fill(img, cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=3 * s), rng)


def paste_stones(target, donor, donor_erased, donor_mask, rng):
    """Add the stones of a donor scan to a Normal scan at a similar body position (label Stone)."""
    size = target.shape[0]
    delta = np.clip(donor.astype(np.float32) - donor_erased, 0, None)
    out, m = target.astype(np.float32), np.zeros_like(donor_mask)
    near = cv2.dilate(donor_mask, np.ones((3, 3), np.uint8), iterations=3 * max(1, size // 512))
    smooth = cv2.GaussianBlur(target, (0, 0), 3 * max(1, size // 512))
    soft = smooth[(smooth > 60) & (smooth < 215)]  # kidneys are the brightest soft tissue after contrast
    low = np.percentile(soft, 82) if soft.size else 255
    n, lab = cv2.connectedComponents(near, connectivity=8)
    for k in range(1, n):
        ys, xs = np.nonzero(lab == k)
        for _ in range(25):
            dy, dx = rng.integers(-size // 9, size // 9 + 1, 2)
            y, x = ys + dy, xs + dx
            if y.min() < 0 or x.min() < 0 or y.max() >= size or x.max() >= size:
                continue
            tissue = smooth[y, x]
            if tissue.min() > 0.8 * low and low < tissue.mean() < 215:   # inside a kidney, not bone
                out[y, x] += delta[ys, xs]
                m[y, x] |= donor_mask[ys, xs]
                break
    return np.clip(out, 0, 255).astype(np.uint8), m


def stone_bank(M, pos):
    """Shapes of every training stone (cropped masks)."""
    bank = []
    for j in pos:
        n, lab, st, _ = cv2.connectedComponentsWithStats(M[j], connectivity=8)
        for k in range(1, n):
            x, y, w, h = st[k, :4]
            bank.append(np.pad((lab[y:y + h, x:x + w] == k).astype(np.float32), 2))
    return bank


def grow_stones(img, mask, bank, rng):
    """Add 1-4 resized and rotated stone shapes next to an existing stone. Few patients have large or
    branching stones, so this supplies the missing sizes and shapes. The shape is drawn with a natural
    soft edge and its outline sits at half brightness, the same rule the annotations follow."""
    ys, xs = np.nonzero(mask)
    if not len(ys) or not bank:
        return img, mask
    size, unit = img.shape[0], img.shape[0] / 512
    k = rng.integers(len(ys))
    cy, cx = ys[k] + rng.integers(-size // 40, size // 40 + 1), xs[k] + rng.integers(-size // 40, size // 40 + 1)
    base, new = np.exp(rng.uniform(np.log(0.006), np.log(0.07))) * size, np.zeros(img.shape, np.float32)
    for _ in range(rng.integers(1, 5)):
        s = bank[rng.integers(len(bank))]
        want = base * rng.uniform(0.5, 1.3)                                    # length of this piece
        h, w = s.shape
        f = want / (max(h, w) - 4)
        side = int(np.ceil(np.hypot(h, w) * f)) + 2
        A = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(0, 360), f)
        A[:, 2] += (side / 2 - w / 2, side / 2 - h / 2)
        s = cv2.warpAffine(s, A, (side, side), flags=cv2.INTER_LINEAR)
        s = (cv2.GaussianBlur(s, (0, 0), max(0.3, 0.35 * f)) >= 0.5)           # smooth the enlarged pixel steps
        y, x = int(cy - side // 2), int(cx - side // 2)
        if y >= 0 and x >= 0 and y + side <= size and x + side <= size and s.any() \
                and 45 < np.median(img[y:y + side, x:x + side][s]) < 256:
            new[y:y + side, x:x + side][s] = 1
        r = max(2, int(0.45 * want))                                           # the next piece touches this one
        cy, cx = cy + rng.integers(-r, r + 1), cx + rng.integers(-r, r + 1)
    if not new.any():
        return img, mask
    a = cv2.GaussianBlur(new, (0, 0), rng.uniform(0.5, 1.0) * unit)
    grain = cv2.GaussianBlur(rng.normal(0, 1, img.shape).astype(np.float32), (0, 0), 0.7 * unit)
    level = rng.uniform(185, 262) + grain / grain.std() * rng.uniform(2, 10)
    out = np.maximum(img, np.clip(img * (1 - a) + level * a, 0, 255))
    return out.astype(np.uint8), np.maximum(mask, (a >= 0.5).astype(np.uint8))

def decoy(img, mask, rng):
    """Same editing operation on a harmless spot, so edit traces never give the label away."""
    size, r = img.shape[0], int(rng.integers(2, 9) * img.shape[0] / 512)
    for _ in range(8):
        y, x = rng.integers(size // 5, 4 * size // 5, 2)
        if 70 < img[y, x] < 200 and not mask[max(0, y - 3 * r):y + 3 * r, max(0, x - 3 * r):x + 3 * r].any():
            hole = np.zeros_like(mask)
            cv2.circle(hole, (int(x), int(y)), r, 1, -1)
            return _fill(img, hole, rng)
    return img


def tall(img):
    """True for coronal/sagittal body shapes, False for axial ones."""
    ys, xs = np.nonzero(img > 25)
    return np.ptp(ys) > np.ptp(xs) if len(ys) else False


class Batches(keras.utils.PyDataset):
    """Balanced training batches / ordered evaluation batches from in-memory arrays.

    kind='cls'  -> x, label             kind='guided' -> x, {label, heat}
    kind='seg'  -> x, mask (random patches of size `patch` while training)
    """

    def __init__(self, X, M, y, batch, kind, train, patch=None, heat_stride=16, steps=None, seed=0,
                 counterfactual=True, grow=0.4, centre=0.7, **kw):
        super().__init__(**kw)
        self.X, self.M, self.y = X, M, np.asarray(y).astype(int)
        self.batch, self.kind, self.train, self.patch = batch, kind, train, patch
        self.hs, self.seed, self.epoch = heat_stride, seed, 0
        self.pos, self.neg = np.where(self.y == 1)[0], np.where(self.y == 0)[0]
        self.steps = steps or int(np.ceil(len(X) / batch))
        self.cf, self.grow, self.centre = train and counterfactual, grow, centre
        if self.cf:
            r = np.random.default_rng(seed)
            self.erased = {int(j): erase_stones(X[j], M[j], r) for j in self.pos}
            self.bank = stone_bank(M, self.pos)
            shape = np.array([tall(a) for a in X])
            self.donors = {t: self.pos[shape[self.pos] == t] for t in (False, True)}
            self.shape = shape

    def _pick(self, j, rng):
        """Real sample, or its counterfactual with the opposite label."""
        img, m, y = self.X[j], self.M[j], self.y[j]
        if not self.cf:
            return img, m, y
        if y == 1 and rng.random() < 0.3:         # Normal scan + stones -> Stone
            t = rng.choice(self.neg)
            d = int(rng.choice(self.donors[bool(self.shape[t])]))
            a, b = paste_stones(self.X[t], self.X[d], self.erased[d], self.M[d], rng)
            if b.any():
                img, m = a, b
        elif y == 0 and rng.random() < 0.5:       # Stone scan - stones -> Normal
            d = int(rng.choice(self.pos))
            img, m = self.erased[d], np.zeros_like(m)
        if y == 1 and rng.random() < self.grow:
            img, m = grow_stones(img, m, self.bank, rng)
        if rng.random() < 0.3:
            img = decoy(img, m, rng)
        return img, m, y

    def __len__(self):
        return self.steps

    def on_epoch_end(self):
        self.epoch += 1

    def _patch(self, img, m, rng):
        p, (h, w) = self.patch, img.shape
        if m.any() and rng.random() < self.centre:
            ys, xs = np.nonzero(m)
            k = rng.integers(len(ys))
            cy, cx = ys[k] + rng.integers(-p // 3, p // 3 + 1), xs[k] + rng.integers(-p // 3, p // 3 + 1)
        else:
            ys, xs = np.nonzero(img[::16, ::16] > 40)          # anywhere inside the body
            k = rng.integers(len(ys)) if len(ys) else 0
            cy, cx = (ys[k] * 16, xs[k] * 16) if len(ys) else (h // 2, w // 2)
        y0, x0 = int(np.clip(cy - p // 2, 0, h - p)), int(np.clip(cx - p // 2, 0, w - p))
        return img[y0:y0 + p, x0:x0 + p], m[y0:y0 + p, x0:x0 + p]

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        if self.train:                            # half the batch from each class
            share = 0.5 if self.kind != "seg" else 0.67
            n = int(round(self.batch * share))
            idx = np.r_[rng.choice(self.pos, n), rng.choice(self.neg, self.batch - n)]
        else:
            idx = np.arange(i * self.batch, min(len(self.X), (i + 1) * self.batch))
        xs, ms = [], []
        for j in idx:
            img, m = self.X[j], self.M[j]
            if self.train:
                img, m, _ = self._pick(j, rng)
                img, m = augment(img, m, rng)
                if self.patch:
                    img, m = self._patch(img, m, rng)
            xs.append(as_input(img))
            ms.append(m.astype(np.float32)[..., None])
        x, m, lab = np.stack(xs), np.stack(ms), self.y[idx].astype(np.float32)[:, None]
        if self.kind == "seg":
            return x, m
        if self.kind == "cls":
            return x, lab
        s = self.hs                               # max-pool the mask onto the heat-map grid
        b, h, w, _ = m.shape
        heat = m.reshape(b, h // s, s, w // s, s).max((2, 4))[..., None]
        return x, {"label": lab, "heat": heat}


def load_arrays(paths, mask_paths, size, workers=8):
    """Load and body-crop a list of images (mask path None/'' -> empty mask)."""
    from concurrent.futures import ThreadPoolExecutor

    paths, mask_paths = list(paths), list(mask_paths)
    X = np.empty((len(paths), size, size), np.uint8)      # filled in place: no second copy in RAM
    Y = np.empty_like(X)

    def one(i):
        g, mp = read_gray(paths[i]), mask_paths[i]
        m = read_gray(mp) if str(mp) else np.zeros_like(g)
        X[i], Y[i], _ = crop_square(g, size, m)

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(paths))))
    return X, Y
