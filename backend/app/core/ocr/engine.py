"""Step 4: handwriting recognition.

Engines (selected with HAES_OCR_ENGINE, default "auto"):
  * trocr     - Microsoft TrOCR (transformer OCR pre-trained on IAM handwriting),
                downloaded from the Hugging Face Hub on first use.
  * crnn      - our CRNN-CTC model trained in ml/ocr (models/crnn_handwriting.pt),
                works fully offline.
  * tesseract - Tesseract 5 LSTM (needs the tesseract binary), best for neat print.
"auto" uses the CRNN (fast, offline), then TrOCR, then Tesseract, whichever loads first.
Pages that already carry a text layer (typed / digital PDFs) skip recognition.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from app.config import settings
from app.core.ocr.segmentation import LineCrop, segment_lines, split_words
from app.core.preprocessing import Page

log = logging.getLogger("haes.ocr")


@dataclass
class OCRLine:
    page: int
    index: int
    text: str
    confidence: float
    box: tuple[int, int, int, int] = (0, 0, 0, 0)


@dataclass
class OCRResult:
    engine: str
    lines: list[OCRLine] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(l.text for l in self.lines if l.text.strip())

    @property
    def confidence(self) -> float:
        c = [l.confidence for l in self.lines if l.text.strip()]
        return float(np.mean(c)) if c else 0.0


def tight_crop(gray: np.ndarray, margin: int = 3) -> np.ndarray:
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    b = cv2.morphologyEx(b, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    ys, xs = np.where(b > 0)
    if len(xs) == 0:
        return gray
    return gray[max(0, ys.min() - margin): ys.max() + margin + 1, max(0, xs.min() - margin): xs.max() + margin + 1]


class CRNNEngine:
    name = "crnn"

    def __init__(self):
        import torch

        from app.core.ocr.crnn import load_crnn

        if not settings.crnn_path.exists():
            raise FileNotFoundError(settings.crnn_path)
        torch.set_num_threads(settings.onnx_threads)
        self.torch = torch
        self.model = load_crnn(settings.crnn_path)

    def _prep(self, img: np.ndarray) -> np.ndarray:
        img = tight_crop(img)
        h, w = img.shape
        nw = max(8, int(round(w * 32 / h)))
        img = cv2.resize(img, (nw, 32), interpolation=cv2.INTER_AREA)
        paper = int(np.percentile(img, 90))
        img = np.concatenate([img, np.full((32, 8), paper, np.uint8)], 1)
        return 1.0 - img.astype(np.float32) / 255.0

    def recognize(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        from app.core.ocr.crnn import greedy_decode

        out = []
        with self.torch.no_grad():
            for img in images:
                x = self.torch.from_numpy(self._prep(img))[None, None]
                out.extend(greedy_decode(self.model(x)))
        return out

    def recognize_line(self, line: np.ndarray) -> tuple[str, float]:
        parts = self.recognize(split_words(tight_crop(line, 6)))
        text = " ".join(t.strip() for t, _ in parts if t.strip())
        conf = float(np.mean([c for _, c in parts])) if parts else 0.0
        return text, conf


class TrOCREngine:
    name = "trocr"

    def __init__(self):
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.torch = torch
        self.processor = TrOCRProcessor.from_pretrained(settings.trocr_model)
        self.model = VisionEncoderDecoderModel.from_pretrained(settings.trocr_model).eval()

    def recognize_line(self, line: np.ndarray) -> tuple[str, float]:
        from PIL import Image

        rgb = Image.fromarray(cv2.cvtColor(tight_crop(line, 8), cv2.COLOR_GRAY2RGB))
        pixel_values = self.processor(images=rgb, return_tensors="pt").pixel_values
        with self.torch.no_grad():
            out = self.model.generate(pixel_values, max_new_tokens=64, output_scores=True,
                                      return_dict_in_generate=True)
        text = self.processor.batch_decode(out.sequences, skip_special_tokens=True)[0]
        probs = [float(s.softmax(-1).max()) for s in out.scores] if out.scores else [0.0]
        return text.strip(), float(np.mean(probs))


class TesseractEngine:
    name = "tesseract"

    def __init__(self):
        if not shutil.which("tesseract"):
            raise FileNotFoundError("tesseract binary not found")

    def recognize_line(self, line: np.ndarray) -> tuple[str, float]:
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "l.png"
            cv2.imwrite(str(p), tight_crop(line, 10))
            r = subprocess.run(["tesseract", str(p), "stdout", "--psm", "7", "-l", "eng", "tsv"],
                               capture_output=True, text=True, timeout=60)
        words, confs = [], []
        for row in r.stdout.splitlines()[1:]:
            cols = row.split("\t")
            if len(cols) == 12 and cols[11].strip() and float(cols[10]) >= 0:
                words.append(cols[11]); confs.append(float(cols[10]) / 100)
        return " ".join(words), float(np.mean(confs)) if confs else 0.0


_ENGINES: dict[str, object] = {}
_FAILED: set[str] = set()


def get_engine(name: str | None = None):
    name = (name or settings.ocr_engine).lower()
    order = ["crnn", "trocr", "tesseract"] if name == "auto" else [name]
    classes = {"trocr": TrOCREngine, "crnn": CRNNEngine, "tesseract": TesseractEngine}
    for n in order:
        if n in _ENGINES:
            return _ENGINES[n]
        if n in _FAILED:
            continue
        try:
            _ENGINES[n] = classes[n]()
            log.info("OCR engine loaded: %s", n)
            return _ENGINES[n]
        except Exception as e:  # noqa: BLE001 - try the next engine
            log.warning("OCR engine %s unavailable: %s", n, e)
            _FAILED.add(n)
    raise RuntimeError("No OCR engine available. Train the CRNN or install transformers / tesseract.")


def available_engines() -> dict[str, bool]:
    return {"trocr": "trocr" in _ENGINES, "crnn": settings.crnn_path.exists(),
            "tesseract": shutil.which("tesseract") is not None}


def recognize_pages(pages: list[Page], engine_name: str | None = None, use_text_layer: bool = True) -> OCRResult:
    if use_text_layer and pages and all(len(p.text_layer) > 20 for p in pages):
        lines = []
        for p in pages:
            for i, t in enumerate(p.text_layer.splitlines()):
                if t.strip():
                    lines.append(OCRLine(p.number, i, t.strip(), 1.0))
        return OCRResult("pdf-text-layer", lines)

    engine = get_engine(engine_name)
    result = OCRResult(engine.name)
    for p in pages:
        crops: list[LineCrop] = segment_lines(p.clean, p.binary, p.number)
        for c in crops:
            text, conf = engine.recognize_line(c.image)
            result.lines.append(OCRLine(p.number, c.index, text, conf, c.box))
    return result
