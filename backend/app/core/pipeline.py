"""End-to-end evaluation pipeline (Steps 1-10 of the project methodology)."""
from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import cv2

from app.config import settings
from app.core.ocr.engine import recognize_pages
from app.core.preprocessing import Page, image_to_page, pdf_to_pages, preprocess
from app.core.reference import get_reference
from app.core.report import build_report
from app.core.scoring import MODES, overall_feedback, rescore, score_question
from app.core.text_processing import SpellCorrector, normalize, segment_answers

log = logging.getLogger("haes.pipeline")
Progress = Callable[[str, float], None]

STAGES = [
    ("upload", "Script received"),
    ("convert", "Converting PDF pages to images"),
    ("preprocess", "Denoising, deskewing and binarising"),
    ("ocr", "Recognising handwriting"),
    ("segment", "Cleaning text and splitting answers"),
    ("reference", "Preparing reference answers"),
    ("score", "Semantic encoding and adaptive scoring"),
    ("report", "Generating PDF report"),
    ("done", "Evaluation complete"),
]


def grade_of(pct: float) -> str:
    for cut, g in [(90, "O"), (80, "A+"), (70, "A"), (60, "B+"), (50, "B"), (40, "C"), (0, "F")]:
        if pct >= cut:
            return g
    return "F"


def load_pages(data: bytes, filename: str) -> list[Page]:
    if filename.lower().endswith(".pdf") or data[:4] == b"%PDF":
        return pdf_to_pages(data)
    return [image_to_page(data)]


def evaluate_script(
    data: bytes,
    filename: str,
    questions: list[dict],
    mode: str = "moderate",
    evaluation_id: str = "eval",
    student_name: str = "",
    roll_number: str = "",
    exam_title: str = "",
    ocr_engine: str | None = None,
    use_text_layer: bool = True,
    progress: Progress | None = None,
) -> dict:
    """questions: [{number, question, max_marks, reference_answer?, reference_source?}]"""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {list(MODES)}")
    step = progress or (lambda stage, frac: None)
    timings, t = {}, time.time()

    def tick(name):
        nonlocal t
        timings[name] = round(time.time() - t, 2); t = time.time()

    step("convert", 0.05)
    pages = load_pages(data, filename)
    tick("convert")

    step("preprocess", 0.15)
    for p in pages:
        preprocess(p)
    tick("preprocess")
    prev_dir = settings.storage_dir / "previews" / evaluation_id
    prev_dir.mkdir(parents=True, exist_ok=True)
    for p in pages[:6]:
        small = cv2.resize(p.clean, (900, int(900 * p.clean.shape[0] / p.clean.shape[1])))
        cv2.imwrite(str(prev_dir / f"page_{p.number}.jpg"), small, [cv2.IMWRITE_JPEG_QUALITY, 80])

    step("ocr", 0.3)
    ocr = recognize_pages(pages, ocr_engine, use_text_layer)
    tick("ocr")

    step("segment", 0.6)
    domain = " ".join(q["question"] + " " + (q.get("reference_answer") or "") for q in questions)
    corrector = SpellCorrector(domain)
    raw_text = ocr.text
    corrected = corrector.correct(normalize(raw_text)) if ocr.engine != "pdf-text-layer" else raw_text
    # keep line breaks for segmentation
    corrected_lines = "\n".join(corrector.correct(l) if ocr.engine != "pdf-text-layer" else l
                                for l in raw_text.splitlines())
    answers = segment_answers(corrected_lines, [int(q["number"]) for q in questions])
    tick("segment")

    step("reference", 0.7)
    refs = {}
    for q in questions:
        src = q.get("reference_source") or ("teacher" if q.get("reference_answer") else "auto")
        ref = get_reference(q["question"], q.get("reference_answer"), src)
        refs[int(q["number"])] = ref
    tick("reference")

    step("score", 0.8)
    results = []
    for q in questions:
        n = int(q["number"])
        ref = refs[n]
        if ref is None:
            ref_text, ref_src = "", "unavailable"
        else:
            ref_text, ref_src = ref.text, ref.source + (f" ({ref.url})" if ref.url else "")
        res = score_question(n, q["question"], ref_text or q["question"], ref_src, answers.get(n, ""),
                             float(q.get("max_marks", 5)), mode)
        results.append(res.dict())
    tick("score")

    total = sum(r["marks"] for r in results)
    mx = sum(r["max_marks"] for r in results)
    pct = 100 * total / mx if mx else 0
    ev = {
        "id": evaluation_id, "student_name": student_name, "roll_number": roll_number, "exam_title": exam_title,
        "mode": mode, "pages": len(pages), "ocr_engine": ocr.engine, "ocr_confidence": round(ocr.confidence, 3),
        "ocr_text": raw_text, "corrected_text": corrected, "spelling_fixes": corrector.changes[:200],
        "ocr_lines": [l.__dict__ for l in ocr.lines], "questions": results,
        "total_marks": total, "max_marks": mx, "percentage": round(pct, 2), "grade": grade_of(pct),
        "overall_feedback": overall_feedback(results, mode), "skew_angles": [p.skew_angle for p in pages],
    }

    step("report", 0.92)
    ev["report_path"] = str(make_report(ev))
    tick("report")
    ev["timings"] = timings
    step("done", 1.0)
    return ev


def make_report(ev: dict) -> Path:
    out = settings.storage_dir / "reports" / f"{ev['id']}_{ev['mode']}.pdf"
    return build_report(ev, out)


def change_mode(ev: dict, mode: str) -> dict:
    """Re-apply a different strictness without re-running OCR / BERT."""
    for q in ev["questions"]:
        rescore(q, mode)
    ev["mode"] = mode
    ev["total_marks"] = sum(q["marks"] for q in ev["questions"])
    pct = 100 * ev["total_marks"] / ev["max_marks"] if ev["max_marks"] else 0
    ev["percentage"], ev["grade"] = round(pct, 2), grade_of(pct)
    ev["overall_feedback"] = overall_feedback(ev["questions"], mode)
    ev["report_path"] = str(make_report(ev))
    return ev
