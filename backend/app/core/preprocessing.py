"""Steps 2-3 of the pipeline: PDF -> page images -> clean, deskewed, binarised pages."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from app.config import settings


@dataclass
class Page:
    number: int
    image: np.ndarray            # original page, grayscale uint8
    clean: np.ndarray | None = None   # denoised + deskewed grayscale
    binary: np.ndarray | None = None  # ink = 255, paper = 0
    text_layer: str = ""         # embedded text (typed / digital PDFs)
    skew_angle: float = 0.0


def pdf_to_pages(pdf_bytes: bytes, dpi: int | None = None) -> list[Page]:
    """Render every PDF page to a grayscale image with PyMuPDF."""
    import pymupdf

    dpi = dpi or settings.pdf_dpi
    pages = []
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        for i, p in enumerate(doc):
            pix = p.get_pixmap(dpi=dpi, colorspace=pymupdf.csGRAY)
            img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width).copy()
            pages.append(Page(number=i + 1, image=img, text_layer=p.get_text().strip()))
    return pages


def image_to_page(data: bytes, number: int = 1) -> Page:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Could not decode image")
    return Page(number=number, image=img)


def estimate_skew(binary: np.ndarray) -> float:
    """Skew angle in degrees from the dominant orientation of text lines."""
    h, w = binary.shape
    small = cv2.resize(binary, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    smear = cv2.dilate(small, cv2.getStructuringElement(cv2.MORPH_RECT, (25, 3)))
    best, best_score = 0.0, -1.0
    for ang in np.arange(-6, 6.01, 0.5):  # projection-profile search
        M = cv2.getRotationMatrix2D((small.shape[1] / 2, small.shape[0] / 2), ang, 1)
        rot = cv2.warpAffine(smear, M, (small.shape[1], small.shape[0]))
        prof = rot.sum(1).astype(np.float64)
        score = float(np.var(prof))
        if score > best_score:
            best, best_score = float(ang), score
    return best


def remove_rule_lines(binary: np.ndarray) -> np.ndarray:
    """Remove printed ruled / margin lines that would confuse the recogniser."""
    h, w = binary.shape
    horiz = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(40, w // 8), 1)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(40, h // 6))))
    return cv2.subtract(binary, cv2.bitwise_or(horiz, vert))


def preprocess(page: Page) -> Page:
    img = page.image
    # normalise background / illumination (photographed scripts)
    bg = cv2.medianBlur(cv2.resize(img, (img.shape[1] // 8, img.shape[0] // 8)), 11)
    bg = cv2.resize(bg, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    norm = cv2.divide(img, bg, scale=255)
    den = cv2.fastNlMeansDenoising(norm, None, h=7, templateWindowSize=7, searchWindowSize=15)
    binary = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 15)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))  # specks

    angle = estimate_skew(binary)
    if abs(angle) > 0.25:
        M = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1)
        den = cv2.warpAffine(den, M, (img.shape[1], img.shape[0]), borderValue=255, flags=cv2.INTER_LINEAR)
        binary = cv2.warpAffine(binary, M, (img.shape[1], img.shape[0]), borderValue=0, flags=cv2.INTER_NEAREST)
    page.clean, page.binary, page.skew_angle = den, remove_rule_lines(binary), angle
    return page
