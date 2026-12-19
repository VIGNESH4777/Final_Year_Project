"""
Evaluate a handwritten answer script from the command line (no web server needed).

    python scripts/evaluate_cli.py samples/sample_answer_script.pdf samples/sample_exam.json --mode strict

Prints question-wise marks and writes the PDF report to storage/reports/.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.pipeline import evaluate_script  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("script", help="answer script PDF / PNG / JPG")
    ap.add_argument("exam", help="exam JSON with a 'questions' list (see samples/sample_exam.json)")
    ap.add_argument("--mode", default="moderate", choices=["easy", "moderate", "strict"])
    ap.add_argument("--engine", default=None, choices=["auto", "trocr", "crnn", "tesseract"])
    ap.add_argument("--student", default="")
    a = ap.parse_args()

    exam = json.loads(Path(a.exam).read_text())
    data = Path(a.script).read_bytes()
    ev = evaluate_script(data, Path(a.script).name, exam["questions"], a.mode, "cli_" + Path(a.script).stem,
                         student_name=a.student, exam_title=exam.get("title", ""), ocr_engine=a.engine,
                         progress=lambda s, f: print(f"  [{int(f * 100):3d}%] {s}", file=sys.stderr))
    print(f"\nOCR engine: {ev['ocr_engine']}  (confidence {ev['ocr_confidence']:.0%})")
    for q in ev["questions"]:
        print(f"\nQ{q['number']}  {q['marks']:g}/{q['max_marks']:g}  {q['verdict']}")
        print(f"   answer  : {q['student_answer'][:110]}")
        print(f"   feedback: {q['feedback'][:160]}")
    print(f"\nTotal {ev['total_marks']:g}/{ev['max_marks']:g} ({ev['percentage']:.1f}%), grade {ev['grade']}, {a.mode} mode")
    print(f"Report: {ev['report_path']}")


if __name__ == "__main__":
    main()
