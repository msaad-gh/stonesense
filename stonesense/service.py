"""The only place where the interface talks to the models.

To use another model, or a remote API, keep `status` and `analyze()` and change what is inside.
The interface needs nothing else.
"""
import threading
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


@dataclass
class Detection:
    stone: bool
    score: float                    # classifier's stone score, 0 to 1
    threshold: float                # a stone is reported from this score up
    mask: np.ndarray                # 1 where a stone was marked, same size as the image
    boxes: list = field(default_factory=list)  # (x, y, width, height), largest first


class DetectionService:
    """Loads the models in the background, so the page opens at once and shows 'not ready' meanwhile."""

    def __init__(self, root):
        self.root, self.status, self._pipe = Path(root), "loading", None
        self._lock = threading.Lock()  # one analysis at a time, also after a cancelled one
        threading.Thread(target=self._load, daemon=True).start()

    def _load(self):
        try:
            from ksd.infer import StonePipeline
            pipe = StonePipeline(self.root)
            blank = np.zeros((64, 64), np.uint8)  # the first prediction is slow: do it now
            pipe.predict(blank)
            pipe.mask(blank)
            self._pipe, self.status = pipe, "ready"
        except Exception:
            traceback.print_exc()
            self.status = "failed"

    def analyze(self, path):
        import cv2
        with self._lock:
            r = self._pipe.predict(read_image(path))
        n, _, st, _ = cv2.connectedComponentsWithStats(r["mask"].astype(np.uint8), connectivity=8)
        boxes = [tuple(int(v) for v in s[:4]) for s in sorted(st[1:n].tolist(), key=lambda s: -s[4])]
        return Detection(r["label"] == "Stone", r["prob"], self._pipe.cfg["cls_threshold"], r["mask"], boxes)


def read_image(path):
    """RGB array, turned the way a browser shows it."""
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im)
        if im.mode.startswith("I"):  # 16-bit PNG
            im = Image.fromarray((np.asarray(im).clip(0, 65535) // 256).astype(np.uint8))
        return np.asarray(im.convert("RGB"))
