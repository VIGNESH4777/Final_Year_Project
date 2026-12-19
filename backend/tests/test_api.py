"""API and end-to-end tests. Needs the MiniLM model (scripts/download_models.py)
and at least one OCR engine (CRNN model or tesseract)."""
import json
import os
import tempfile
import time
from pathlib import Path

import pytest

os.environ.setdefault("HAES_STORAGE_DIR", tempfile.mkdtemp())
from fastapi.testclient import TestClient  # noqa: E402

from app.config import settings  # noqa: E402
from app.main import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
REF = ("Overfitting occurs when a model learns the training data too well, including its noise, so it performs "
       "well on training data but poorly on unseen test data. It can be reduced by regularization or dropout.")
needs_models = pytest.mark.skipif(not (settings.minilm_dir / "model.onnx").exists(), reason="MiniLM not downloaded")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health").json()
    assert r["status"] == "ok"


def test_exam_crud(client):
    body = {"title": "Test", "questions": [{"number": 1, "question": "What is overfitting?", "max_marks": 5,
                                             "reference_answer": REF}]}
    e = client.post("/api/exams", json=body).json()
    assert client.get(f"/api/exams/{e['id']}").json()["title"] == "Test"
    dup = {**body, "questions": body["questions"] * 2}
    assert client.post("/api/exams", json=dup).status_code == 400


@needs_models
def test_score_text_ranks_answers(client):
    def score(ans):
        return client.post("/api/score-text", json={"question": "What is overfitting and how can it be reduced?",
                                                    "reference_answer": REF, "student_answer": ans}).json()
    good = score("Overfitting is when the model memorises training data and noise so it fails on new test data. "
                 "Use dropout or regularization.")
    off = score("Paris is the capital of France.")
    empty = score("")
    assert good["relevance"] > off["relevance"]
    assert empty["marks"] == 0 and off["marks"] <= 1


@needs_models
def test_end_to_end_sample_script(client):
    pdf = ROOT / "samples" / "sample_answer_script.pdf"
    exam = json.loads((ROOT / "samples" / "sample_exam.json").read_text())
    r = client.post("/api/evaluations", files={"file": (pdf.name, pdf.read_bytes(), "application/pdf")},
                    data={"mode": "moderate", "questions": json.dumps(exam["questions"]), "student_name": "Test"})
    assert r.status_code == 200, r.text
    eid = r.json()["id"]
    for _ in range(240):
        ev = client.get(f"/api/evaluations/{eid}").json()
        if ev["status"] in ("done", "failed"):
            break
        time.sleep(0.5)
    assert ev["status"] == "done", ev.get("error")
    res = ev["result"]
    assert len(res["questions"]) == 4 and res["max_marks"] == 20
    assert all(q["student_answer"] for q in res["questions"]), "every answer should be found"
    assert res["total_marks"] >= 10  # the sample student's answers are mostly correct
    strict = client.post(f"/api/evaluations/{eid}/mode/strict").json()
    assert strict["total_marks"] <= res["total_marks"]
    rep = client.get(f"/api/evaluations/{eid}/report")
    assert rep.status_code == 200 and rep.content[:4] == b"%PDF"
