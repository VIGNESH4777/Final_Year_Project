"""
End-to-end benchmark on the bundled sample scripts: OCR accuracy of the extracted
answers against the known text, plus marks in every mode.

    python scripts/benchmark_samples.py [--engine crnn|tesseract|trocr]

Writes ml/results/e2e_samples.json.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.pipeline import change_mode, evaluate_script  # noqa: E402


def lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", default="crnn")
    a = ap.parse_args()
    exam = json.loads((ROOT / "samples" / "sample_exam.json").read_text())
    truth = json.loads((ROOT / "samples" / "ground_truth_answers.json").read_text())
    out = {"engine": a.engine, "scripts": {}}
    for fname, answers in truth.items():
        ev = evaluate_script((ROOT / "samples" / fname).read_bytes(), fname, exam["questions"], "moderate",
                             f"bench_{Path(fname).stem}", ocr_engine=a.engine)
        ce = cn = we = wn = 0
        for q in ev["questions"]:
            gt, pred = answers[str(q["number"])].lower(), q["student_answer"].lower()
            ce += lev(pred, gt); cn += len(gt)
            we += lev(pred.split(), gt.split()); wn += len(gt.split())
        row = {"answer_cer_after_correction": round(ce / cn, 4), "answer_wer_after_correction": round(we / wn, 4),
               "raw_ocr_confidence": ev["ocr_confidence"], "seconds": round(sum(ev["timings"].values()), 1)}
        for mode in ("easy", "moderate", "strict"):
            e = change_mode(ev, mode)
            row[mode] = {"total": e["total_marks"], "max": e["max_marks"],
                         "per_question": [q["marks"] for q in e["questions"]]}
        out["scripts"][fname] = row
        print(fname, json.dumps(row))
    (ROOT / "ml" / "results" / "e2e_samples.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
