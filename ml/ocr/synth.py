"""
Synthetic handwriting dataset generator.

Real handwriting corpora such as IAM need a sign-up, so the CRNN is trained on
handwriting rendered from 59 open-licence handwriting fonts (Google Fonts,
OFL / Apache 2.0) with augmentations that imitate real scans: slant, rotation,
elastic warping, stroke thickness, blur, paper texture, ruled lines and noise.

Fonts are split into TRAIN and TEST so that the test set measures how the
model copes with writing styles it has never seen.

Usage:
    python ml/ocr/synth.py --train 90000 --val 6000 --test 6000
"""
from __future__ import annotations

import argparse
import json
import random
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
FONT_DIR = ROOT / "ml" / "ocr" / "fonts"
OUT_DIR = ROOT / "ml" / "data" / "processed" / "ocr"

IMG_H, IMG_W = 32, 256
MAX_LEN = 28
CHARSET = (
    " abcdefghijklmnopqrstuvwxyz"
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    "0123456789.,;:'\"!?()-/%+=&"
)

# Fonts held out entirely for testing (unseen "writers")
TEST_FONTS = {
    "Kalam-Light.ttf", "IndieFlower-Regular.ttf", "EduQLDBeginner[wght].ttf",
    "Caveat[wght].ttf", "GochiHand-Regular.ttf", "Neucha.ttf",
    "Schoolbell-Regular.ttf", "Sriracha-Regular.ttf",
}
# Very decorative scripts that are rarely seen in exam scripts: train only, low weight
RARE_FONTS = {"Zeyada.ttf", "LaBelleAurore.ttf", "Sacramento-Regular.ttf",
              "DawningofaNewDay.ttf", "HomemadeApple-Regular.ttf", "Kristi-Regular.ttf"}


def font_supports(path: Path, chars: str) -> set[str]:
    cmap = TTFont(str(path)).getBestCmap() or {}
    return {c for c in chars if ord(c) in cmap or c == " "}


def build_vocab() -> list[str]:
    """Words from the IAM-derived corpus plus domain words from the grading datasets."""
    words: list[str] = []
    raw = ROOT / "ml" / "data" / "raw"
    text = (raw / "text_corpus.txt").read_text(encoding="utf-8", errors="ignore")
    for f in ["mohler_answers.csv", "digiklausur_answers.csv", "mohler_questions.csv"]:
        text += " " + (raw / f).read_text(encoding="latin1", errors="ignore")
    text = re.sub(r"<[^>]+>", " ", text)
    for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'\-]*[A-Za-z0-9.,;:!?)]?|[A-Za-z]", text):
        if all(c in CHARSET for c in w) and len(w) <= 18:
            words.append(w)
    return words


def make_text(words: list[str], rng: random.Random) -> str:
    r = rng.random()
    if r < 0.06:  # question numbers / marks style tokens
        return rng.choice(["Q", "Ans", "Q.", "Ans:", "Q1", "Answer"]) + rng.choice(
            [f"{rng.randint(1, 20)}", f"{rng.randint(1, 20)}.", f" {rng.randint(1, 20)})", f"{rng.randint(1, 9)}:"])
    if r < 0.10:
        return str(rng.choice([rng.randint(0, 9999), round(rng.uniform(0, 100), 2)]))
    n = rng.choices([1, 2, 3, 4, 5], weights=[30, 30, 22, 12, 6])[0]
    start = rng.randrange(0, len(words) - n)
    t = " ".join(words[start:start + n])
    if rng.random() < 0.15:
        t = t.lower()
    if rng.random() < 0.05:
        t = t.capitalize()
    return t[:MAX_LEN].strip() or "a"


def paper(h: int, w: int, rng: np.random.Generator) -> np.ndarray:
    base = rng.integers(205, 256)
    img = np.full((h, w), base, np.uint8)
    noise = rng.normal(0, rng.uniform(1, 7), (h // 4 + 1, w // 4 + 1)).astype(np.float32)
    noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:  # ruled line
        y = int(h * rng.uniform(0.78, 0.95))
        cv2.line(img, (0, y), (w, y), int(base - rng.integers(30, 90)), 1)
    if rng.random() < 0.1:  # margin line
        x = int(w * rng.uniform(0.0, 0.08))
        cv2.line(img, (x, 0), (x, h), int(base - rng.integers(30, 80)), 1)
    return img


def elastic(img: np.ndarray, rng: np.random.Generator, alpha: float) -> np.ndarray:
    h, w = img.shape
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 6) * alpha
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, (h, w)).astype(np.float32), (0, 0), 6) * alpha
    x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, x + dx, y + dy, cv2.INTER_LINEAR, borderValue=0)


def render(text: str, font_path: Path, seed: int) -> np.ndarray | None:
    rng = np.random.default_rng(seed)
    size = int(rng.integers(34, 52))
    try:
        font = ImageFont.truetype(str(font_path), size)
    except OSError:
        return None
    l, t, r, b = font.getbbox(text)
    pad = 12
    W, H = r - l + 2 * pad + int(rng.integers(0, 20)), b - t + 2 * pad
    canvas = Image.new("L", (max(W, 8), max(H, 8)), 0)
    ImageDraw.Draw(canvas).text((pad - l + int(rng.integers(0, 10)), pad - t), text, font=font, fill=255)
    ink = np.array(canvas)

    # stroke thickness
    k = rng.random()
    if k < 0.25:
        ink = cv2.erode(ink, np.ones((2, 2), np.uint8))
    elif k < 0.55:
        ink = cv2.dilate(ink, np.ones((2, 2), np.uint8))
    # slant + rotation
    h, w = ink.shape
    shear = rng.uniform(-0.35, 0.35)
    ang = np.deg2rad(rng.uniform(-3, 3))
    M = np.array([[np.cos(ang), -np.sin(ang) + shear, 0], [np.sin(ang), np.cos(ang), 0]], np.float32)
    M[0, 2] = -min(0, shear * h) + 2
    ink = cv2.warpAffine(ink, M, (int(w + abs(shear) * h) + 4, h), borderValue=0)
    if rng.random() < 0.7:
        ink = elastic(ink, rng, rng.uniform(1.0, 3.5))
    # wavy baseline
    if rng.random() < 0.4:
        h, w = ink.shape
        amp, per = rng.uniform(0.5, 3), rng.uniform(60, 250)
        x, y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        ink = cv2.remap(ink, x, y + amp * np.sin(x / per * 2 * np.pi), cv2.INTER_LINEAR, borderValue=0)

    ys, xs = np.where(ink > 40)
    if len(xs) == 0:
        return None
    ink = ink[max(0, ys.min() - 3): ys.max() + 4, max(0, xs.min() - 3): xs.max() + 4]

    # compose onto paper with ink colour
    h, w = ink.shape
    bg = paper(h, w, rng)
    ink_level = int(rng.integers(0, 90))
    a = ink.astype(np.float32) / 255.0 * rng.uniform(0.75, 1.0)
    img = (bg * (1 - a) + ink_level * a).astype(np.uint8)
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 1.0))
    if rng.random() < 0.3:
        img = np.clip(img + rng.normal(0, rng.uniform(2, 10), img.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.2:  # jpeg artefacts
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 80))])
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return normalize(img)


def normalize(img: np.ndarray) -> np.ndarray | None:
    """Resize a grayscale line image to IMG_H, keep aspect, right-pad to IMG_W (white).
    Returns a dark-ink-on-white uint8 array or None if the text is too wide."""
    h, w = img.shape
    nw = max(1, int(round(w * IMG_H / h)))
    if nw > IMG_W:
        if nw > IMG_W * 1.25:
            return None
        nw = IMG_W
    img = cv2.resize(img, (nw, IMG_H), interpolation=cv2.INTER_AREA)
    out = np.full((IMG_H, IMG_W), 255, np.uint8)
    fill = int(np.median(img[:, : max(2, nw // 10)])) if nw > 4 else 255
    out[:, :] = max(fill, 180)
    out[:, :nw] = img
    return out


def _job(args):
    text, font, seed = args
    return text, render(text, FONT_DIR / font, seed)


def generate(split: str, n: int, fonts: list[str], words: list[str], support: dict, seed: int):
    rng = random.Random(seed)
    weights = [0.35 if f in RARE_FONTS else 1.0 for f in fonts]
    jobs = []
    while len(jobs) < n * 1.08:
        font = rng.choices(fonts, weights=weights)[0]
        text = make_text(words, rng)
        if not set(text) <= support[font]:
            continue
        jobs.append((text, font, rng.randrange(1 << 30)))
    imgs, labels = [], []
    with Pool(2) as pool:
        for text, img in pool.imap(_job, jobs, chunksize=256):
            if img is not None:
                imgs.append(img)
                labels.append(text)
            if len(imgs) >= n:
                break
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(OUT_DIR / f"{split}_images.npy", np.stack(imgs))
    (OUT_DIR / f"{split}_labels.json").write_text(json.dumps(labels))
    print(f"{split}: {len(imgs)} samples from {len(fonts)} fonts")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=90000)
    ap.add_argument("--val", type=int, default=6000)
    ap.add_argument("--test", type=int, default=6000)
    a = ap.parse_args()

    fonts = sorted(p.name for p in FONT_DIR.glob("*.ttf"))
    support = {f: font_supports(FONT_DIR / f, CHARSET) for f in fonts}
    fonts = [f for f in fonts if len(support[f]) > 60]
    train_fonts = [f for f in fonts if f not in TEST_FONTS]
    test_fonts = [f for f in fonts if f in TEST_FONTS]
    words = build_vocab()
    print(f"{len(words)} vocabulary tokens, {len(train_fonts)} train fonts, {len(test_fonts)} test fonts")
    generate("train", a.train, train_fonts, words, support, 1)
    generate("val", a.val, train_fonts, words, support, 2)
    generate("test", a.test, test_fonts, words, support, 3)
    (OUT_DIR / "meta.json").write_text(json.dumps(
        {"charset": CHARSET, "img_h": IMG_H, "img_w": IMG_W, "train_fonts": train_fonts, "test_fonts": test_fonts}, indent=2))


if __name__ == "__main__":
    main()
