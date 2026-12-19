from fastapi import APIRouter, HTTPException

from app.database import Exam, SessionLocal
from app.schemas import ExamIn, ExamOut

router = APIRouter(prefix="/api/exams", tags=["exams"])


def _out(e: Exam) -> dict:
    return {"id": e.id, "title": e.title, "subject": e.subject, "questions": e.questions,
            "created_at": e.created_at.isoformat() if e.created_at else None}


@router.post("", response_model=ExamOut)
def create_exam(body: ExamIn):
    numbers = [q.number for q in body.questions]
    if len(numbers) != len(set(numbers)):
        raise HTTPException(400, "Question numbers must be unique")
    with SessionLocal() as db:
        e = Exam(title=body.title, subject=body.subject, questions=[q.model_dump() for q in body.questions])
        db.add(e); db.commit(); db.refresh(e)
        return _out(e)


@router.get("")
def list_exams():
    with SessionLocal() as db:
        return [_out(e) for e in db.query(Exam).order_by(Exam.created_at.desc()).all()]


@router.get("/{exam_id}")
def get_exam(exam_id: int):
    with SessionLocal() as db:
        e = db.get(Exam, exam_id)
        if not e:
            raise HTTPException(404, "Exam not found")
        return _out(e)


@router.delete("/{exam_id}")
def delete_exam(exam_id: int):
    with SessionLocal() as db:
        e = db.get(Exam, exam_id)
        if not e:
            raise HTTPException(404, "Exam not found")
        db.delete(e); db.commit()
        return {"deleted": exam_id}
