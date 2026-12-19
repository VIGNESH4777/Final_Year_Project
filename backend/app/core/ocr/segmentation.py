"""Split a preprocessed page into text lines, and long lines into word chunks."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LineCrop:
    page: int
    index: int
    box: tuple[int, int, int, int]   # x, y, w, h on the page
    image: np.ndarray                # grayscale crop (dark ink on light paper)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def segment_lines(gray: np.ndarray, binary: np.ndarray, page_no: int = 1) -> list[LineCrop]:
    h, w = binary.shape
    # smear horizontally so letters of a line join; then project rows
    smear = cv2.dilate(binary, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 60), 1)))
    prof = smear.sum(1) / 255.0
    thresh = max(2.0, 0.02 * prof.max())
    runs = [(a, b) for a, b in _runs(prof > thresh) if b - a >= max(8, h // 150)]
    if not runs:
        return []
    heights = np.array([b - a for a, b in runs])
    med = float(np.median(heights))
    lines: list[tuple[int, int]] = []
    for a, b in runs:  # split abnormally tall bands (touching lines) at the deepest valley
        if b - a > 1.9 * med:
            n = int(round((b - a) / med))
            cuts = [a]
            for k in range(1, n):
                lo, hi = a + int((k - 0.35) * (b - a) / n), a + int((k + 0.35) * (b - a) / n)
                cuts.append(lo + int(np.argmin(prof[lo:hi])))
            cuts.append(b)
            lines += list(zip(cuts[:-1], cuts[1:]))
        else:
            lines.append((a, b))

    out = []
    for i, (a, b) in enumerate(lines):
        pad = int(0.25 * (b - a))
        y0, y1 = max(0, a - pad), min(h, b + pad)
        cols = binary[a:b].sum(0) > 0
        if cols.sum() < 10:
            continue
        xs = np.where(cols)[0]
        x0, x1 = max(0, xs[0] - 8), min(w, xs[-1] + 8)
        ink = binary[a:b, x0:x1].sum() / 255
        if ink < 0.02 * (b - a) * 4:  # dust
            continue
        out.append(LineCrop(page_no, len(out), (int(x0), int(y0), int(x1 - x0), int(y1 - y0)), gray[y0:y1, x0:x1]))
    return out


def split_words(line: np.ndarray, target_h: int = 32, max_w: int = 240) -> list[np.ndarray]:
    """Cut a line image at inter-word gaps into chunks that are at most max_w wide
    after scaling to target_h (the width the CRNN was trained on)."""
    h, w = line.shape
    scale = target_h / h
    if w * scale <= max_w:
        return [line]
    _, b = cv2.threshold(line, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cols = b.sum(0) > 0
    gap_min = max(4, int(0.25 * h))
    gaps = [(s, e) for s, e in _runs(~cols) if e - s >= gap_min]
    cut_points = [(s + e) // 2 for s, e in gaps]
    chunks, start = [], 0
    limit = int(max_w / scale)
    last_ok = None
    for c in cut_points + [w]:
        if c - start > limit and last_ok is not None:
            chunks.append(line[:, start:last_ok]); start = last_ok
        last_ok = c
    chunks.append(line[:, start:w])
    final = []
    for ch in chunks:  # hard split anything still too wide
        while ch.shape[1] * scale > max_w * 1.2:
            k = int(max_w / scale)
            final.append(ch[:, :k]); ch = ch[:, k:]
        final.append(ch)
    return [c for c in final if c.shape[1] > 3]
