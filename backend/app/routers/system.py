"""Health, model metrics, analytics, reference lookup, text scoring and the demo script."""
from __future__ import annotations

import json

from fastapi import APIRouter, HTTPException
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import func

from app.config import settings
from app.core.ocr.engine import available_engines
from app.core.reference import get_reference
from app.core.scoring import MODES, load_models, score_question
from app.database import Evaluation, Exam, SessionLocal
from app.schemas import ReferenceRequest, ScoreTextRequest

router = APIRouter(prefix="/api", tags=["system"])


@router.get("/health")
def health():
    bundle, ft = load_models()
    return {"status": "ok",
            "models": {"bert_encoder": (settings.minilm_dir / "model.onnx").exists(),
                       "scorer_random_forest": bundle is not None, "scorer_finetuned_bert": ft is not None,
                       "ocr": available_engines()},
            "ocr_engine_setting": settings.ocr_engine}


@router.get("/modes")
def modes():
    return [{"id": k, "label": v["label"], "description": v["description"]} for k, v in MODES.items()]


@router.get("/model-metrics")
def model_metrics():
    out = {}
    for key, f in [("scoring", "scoring_metrics.json"), ("ocr", "ocr_metrics.json")]:
        p = settings.root / "ml" / "results" / f
        if p.exists():
            out[key] = json.loads(p.read_text())
    return out


@router.get("/stats")
def stats():
    with SessionLocal() as db:
        done = db.query(Evaluation).filter(Evaluation.status == "done")
        by_mode = {m: c for m, c in db.query(Evaluation.mode, func.count()).filter(Evaluation.status == "done")
                   .group_by(Evaluation.mode).all()}
        return {"exams": db.query(func.count(Exam.id)).scalar(),
                "evaluations": done.count(),
                "average_percentage": round(done.with_entities(func.avg(Evaluation.percentage)).scalar() or 0, 1),
                "by_mode": by_mode}


@router.post("/references/fetch")
async def fetch_reference(body: ReferenceRequest):
    ref = await run_in_threadpool(get_reference, body.question, None, body.source)
    if not ref:
        raise HTTPException(404, "No reference answer found from this source; please type one.")
    return ref.__dict__


@router.post("/score-text")
async def score_text(body: ScoreTextRequest):
    r = await run_in_threadpool(score_question, 1, body.question, body.reference_answer, "teacher",
                                body.student_answer, body.max_marks, body.mode)
    return r.dict()


@router.post("/demo")
def demo(mode: str = "moderate"):
    """Evaluate the bundled sample handwritten script against the sample exam."""
    from app.routers.evaluations import submit

    pdf = settings.root / "samples" / "sample_answer_script.pdf"
    exam = settings.root / "samples" / "sample_exam.json"
    if not pdf.exists() or not exam.exists():
        raise HTTPException(404, "Sample files missing; run scripts/make_sample_script.py")
    ex = json.loads(exam.read_text())
    return submit(pdf.read_bytes(), pdf.name, ex["questions"], mode, None, ex["title"],
                  ex.get("student_name", "Sample Student"), ex.get("roll_number", "DEMO-001"))
