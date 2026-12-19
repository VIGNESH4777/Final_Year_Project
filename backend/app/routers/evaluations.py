"""Upload a script, run the pipeline in the background, poll progress, download the report."""
from __future__ import annotations

import json
import logging
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import TypeAdapter

from app.config import settings
from app.core.pipeline import STAGES, change_mode, evaluate_script
from app.database import Evaluation, Exam, SessionLocal, now
from app.schemas import QuestionIn

router = APIRouter(prefix="/api/evaluations", tags=["evaluations"])
log = logging.getLogger("haes.api")
_pool = ThreadPoolExecutor(max_workers=1)  # one script at a time keeps CPU memory predictable
STAGE_LABEL = dict(STAGES)


def _summary(e: Evaluation, full: bool = False) -> dict:
    d = {"id": e.id, "exam_id": e.exam_id, "exam_title": e.exam_title, "student_name": e.student_name,
         "roll_number": e.roll_number, "filename": e.filename, "mode": e.mode, "status": e.status,
         "stage": e.stage, "stage_label": STAGE_LABEL.get(e.stage, e.stage), "progress": e.progress,
         "error": e.error, "total_marks": e.total_marks, "max_marks": e.max_marks, "percentage": e.percentage,
         "grade": (e.result or {}).get("grade"),
         "created_at": e.created_at.isoformat() if e.created_at else None,
         "finished_at": e.finished_at.isoformat() if e.finished_at else None}
    if full and e.result:
        r = dict(e.result); r.pop("report_path", None)
        d["result"] = r
    return d


def _update(eid: str, **kw):
    with SessionLocal() as db:
        e = db.get(Evaluation, eid)
        for k, v in kw.items():
            setattr(e, k, v)
        db.commit()


def _run(eid: str, data: bytes, filename: str, questions: list[dict], mode: str, engine: str | None):
    try:
        with SessionLocal() as db:
            e = db.get(Evaluation, eid)
            meta = dict(student_name=e.student_name, roll_number=e.roll_number, exam_title=e.exam_title)
        _update(eid, status="running")
        res = evaluate_script(data, filename, questions, mode, eid, ocr_engine=engine,
                              progress=lambda s, f: _update(eid, stage=s, progress=round(f, 3)), **meta)
        _update(eid, status="done", stage="done", progress=1.0, result=res, total_marks=res["total_marks"],
                max_marks=res["max_marks"], percentage=res["percentage"], finished_at=now())
    except Exception as ex:  # noqa: BLE001
        log.error("evaluation %s failed: %s", eid, traceback.format_exc())
        _update(eid, status="failed", error=str(ex)[:500], finished_at=now())


def submit(data: bytes, filename: str, questions: list[dict], mode: str, exam_id: int | None = None,
           exam_title: str = "", student_name: str = "", roll_number: str = "", engine: str | None = None) -> dict:
    eid = uuid.uuid4().hex[:12]
    up = settings.storage_dir / "uploads" / f"{eid}_{Path(filename).name}"
    up.write_bytes(data)
    with SessionLocal() as db:
        e = Evaluation(id=eid, exam_id=exam_id, exam_title=exam_title, student_name=student_name,
                       roll_number=roll_number, filename=filename, mode=mode, status="queued", stage="upload")
        db.add(e); db.commit()
        out = _summary(e)
    _pool.submit(_run, eid, data, filename, questions, mode, engine)
    return out


@router.post("")
async def create_evaluation(
    file: UploadFile = File(..., description="Handwritten answer script (PDF, PNG or JPG)"),
    mode: str = Form("moderate"),
    exam_id: int | None = Form(None),
    questions: str | None = Form(None, description="JSON list of questions, if no exam_id is given"),
    student_name: str = Form(""),
    roll_number: str = Form(""),
    ocr_engine: str | None = Form(None),
):
    if mode not in ("easy", "moderate", "strict"):
        raise HTTPException(400, "mode must be easy, moderate or strict")
    if ocr_engine in ("", "auto"):
        ocr_engine = None
    if ocr_engine not in (None, "crnn", "trocr", "tesseract"):
        raise HTTPException(400, "ocr_engine must be auto, crnn, trocr or tesseract")
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"File larger than {settings.max_upload_mb} MB")
    name = file.filename or "script.pdf"
    if not name.lower().endswith((".pdf", ".png", ".jpg", ".jpeg")):
        raise HTTPException(400, "Upload a PDF, PNG or JPG file")
    title = ""
    if exam_id is not None:
        with SessionLocal() as db:
            ex = db.get(Exam, exam_id)
            if not ex:
                raise HTTPException(404, "Exam not found")
            qs, title = ex.questions, ex.title
    elif questions:
        try:
            qs = [q.model_dump() for q in TypeAdapter(list[QuestionIn]).validate_python(json.loads(questions))]
        except Exception as ex:  # noqa: BLE001
            raise HTTPException(422, f"Invalid questions JSON: {ex}") from ex
    else:
        raise HTTPException(400, "Provide exam_id or questions")
    return submit(data, name, qs, mode, exam_id, title, student_name, roll_number, ocr_engine)


@router.get("")
def list_evaluations(limit: int = 50):
    with SessionLocal() as db:
        rows = db.query(Evaluation).order_by(Evaluation.created_at.desc()).limit(limit).all()
        return [_summary(e) for e in rows]


@router.get("/{eid}")
def get_evaluation(eid: str):
    with SessionLocal() as db:
        e = db.get(Evaluation, eid)
        if not e:
            raise HTTPException(404, "Evaluation not found")
        return _summary(e, full=True)


@router.post("/{eid}/mode/{mode}")
def set_mode(eid: str, mode: str):
    """Re-grade with another strictness instantly (OCR and embeddings are reused)."""
    if mode not in ("easy", "moderate", "strict"):
        raise HTTPException(400, "Unknown mode")
    with SessionLocal() as db:
        e = db.get(Evaluation, eid)
        if not e or e.status != "done":
            raise HTTPException(409, "Evaluation not finished")
        res = change_mode(dict(e.result), mode)
        e.result, e.mode = res, mode
        e.total_marks, e.percentage = res["total_marks"], res["percentage"]
        db.commit()
        return _summary(e, full=True)


@router.get("/{eid}/report")
def download_report(eid: str):
    with SessionLocal() as db:
        e = db.get(Evaluation, eid)
        if not e or e.status != "done":
            raise HTTPException(404, "Report not available")
        path = Path(e.result["report_path"])
        name = f"evaluation_{(e.student_name or e.id).replace(' ', '_')}_{e.mode}.pdf"
    if not path.exists():
        raise HTTPException(404, "Report file missing")
    return FileResponse(path, media_type="application/pdf", filename=name)


@router.get("/{eid}/pages/{n}")
def page_preview(eid: str, n: int):
    p = settings.storage_dir / "previews" / eid / f"page_{n}.jpg"
    if not p.exists():
        raise HTTPException(404, "No preview")
    return FileResponse(p, media_type="image/jpeg")


@router.delete("/{eid}")
def delete_evaluation(eid: str):
    with SessionLocal() as db:
        e = db.get(Evaluation, eid)
        if not e:
            raise HTTPException(404, "Evaluation not found")
        db.delete(e); db.commit()
    return {"deleted": eid}
