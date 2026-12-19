"""Steps 7-9: semantic encoding, similarity / relevance prediction and adaptive scoring.

relevance  = trained model's estimate of the human grade (0-1), an ensemble of
             * the fine-tuned MiniLM Siamese scorer (models/minilm_scorer.onnx)
             * a random forest over BERT similarity + lexical features
               (models/answer_scorer.joblib)
marks      = mode-specific mapping of relevance to the question's maximum marks.
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import joblib
import numpy as np

from app.config import settings
from app.core.features import FEATURE_NAMES, extract_features, keywords, stem, words
from app.core.semantic import get_encoder, split_sentences

MODES = {
    # gamma < 1 lifts partial answers; floor = relevance below which no marks are given
    "easy":     {"gamma": 0.70, "floor": 0.12, "full_at": 0.80, "concept_penalty": 0.00, "rounding": "up",
                 "label": "Easy", "description": "Lenient: generous partial credit, full marks for mostly-correct answers."},
    "moderate": {"gamma": 1.00, "floor": 0.20, "full_at": 0.90, "concept_penalty": 0.10, "rounding": "nearest",
                 "label": "Moderate", "description": "Balanced: marks track the predicted human grade."},
    "strict":   {"gamma": 1.45, "floor": 0.32, "full_at": 0.96, "concept_penalty": 0.30, "rounding": "down",
                 "label": "Strict", "description": "Rigorous: higher thresholds, missing key concepts are penalised."},
}


@dataclass
class QuestionResult:
    number: int
    question: str
    max_marks: float
    student_answer: str
    reference_answer: str
    reference_source: str
    relevance: float = 0.0
    similarity: float = 0.0
    concept_coverage: float = 0.0
    marks: float = 0.0
    percentage: float = 0.0
    verdict: str = ""
    matched_concepts: list[str] = field(default_factory=list)
    missing_concepts: list[str] = field(default_factory=list)
    missing_points: list[str] = field(default_factory=list)
    feedback: str = ""
    features: dict = field(default_factory=dict)

    def dict(self):
        return asdict(self)


class FinetunedScorer:
    """ONNX export of the fine-tuned Siamese MiniLM regression model."""

    def __init__(self):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        path = settings.models_dir / "minilm_scorer.onnx"
        opts = ort.SessionOptions(); opts.intra_op_num_threads = settings.onnx_threads
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(str(settings.minilm_dir / "tokenizer.json"))
        self.tok.enable_truncation(128)

    def __call__(self, reference: str, student: str) -> float:
        a, b = self.tok.encode(reference), self.tok.encode(student or ".")
        feed = {"ref_ids": np.array([a.ids], np.int64), "ref_mask": np.array([a.attention_mask], np.int64),
                "stu_ids": np.array([b.ids], np.int64), "stu_mask": np.array([b.attention_mask], np.int64)}
        return float(self.sess.run(None, feed)[0][0])


@lru_cache(maxsize=1)
def load_models():
    bundle = joblib.load(settings.scorer_path) if settings.scorer_path.exists() else None
    ft = None
    if (settings.models_dir / "minilm_scorer.onnx").exists():
        ft = FinetunedScorer()
    return bundle, ft


def predict_relevance(question: str, reference: str, student: str) -> tuple[float, dict]:
    enc = get_encoder()
    f = extract_features(enc, question, reference, student)
    feats = dict(zip(FEATURE_NAMES, map(float, f)))
    if not student.strip() or len(words(student)) < 2:
        return 0.0, feats
    bundle, ft = load_models()
    preds, weights = [], []
    if bundle is not None:
        preds.append(float(bundle["model"].predict(f[None])[0])); weights.append(1 - bundle.get("blend_weight_finetuned", 0.0) if ft else 1.0)
    if ft is not None:
        preds.append(ft(reference, student)); weights.append(bundle.get("blend_weight_finetuned", 0.5) if bundle else 1.0)
    if not preds:  # untrained fallback: calibrated cosine
        preds, weights = [min(1.0, max(0.0, (feats["cos_ref_student"] - 0.2) / 0.7))], [1.0]
    r = float(np.average(preds, weights=weights))
    # off-topic guard: unrelated to both question and reference
    if feats["cos_question_student"] < 0.12 and feats["cos_ref_student"] < 0.2:
        r = min(r, 0.05)
    return float(np.clip(r, 0, 1)), feats


@lru_cache(maxsize=1)
def _common_words() -> set[str]:
    """The ~5000 most frequent English words: too generic to be 'key concepts'."""
    from app.core.text_processing import _base_checker

    freq = _base_checker().word_frequency.dictionary
    return {w for w, _ in sorted(freq.items(), key=lambda kv: -kv[1])[:5000]}


def key_concepts(text: str, exclude_stems: set[str]) -> list[str]:
    common, out, seen = _common_words(), [], set()
    for w in words(text):
        s = stem(w)
        base = {w}  # simple lemmas: learns->learn, computes->compute, propagating->propagate
        if w.endswith("s"): base |= {w[:-1], w[:-2]}
        if w.endswith("ed"): base |= {w[:-2], w[:-1]}
        if w.endswith("ing"): base |= {w[:-3], w[:-3] + "e"}
        if (s in seen or s in exclude_stems or len(w) < 4 or base & common or w.endswith("ly")
                or not keywords(w)):
            continue
        seen.add(s); out.append(w)
    return out


def concept_analysis(question: str, reference: str, student: str) -> tuple[list[str], list[str], list[str], float]:
    """Key (technical) concepts of the reference that the answer covers / misses, plus
    reference sentences (points) with no semantically similar student sentence."""
    q = {stem(w) for w in words(question)}
    order = key_concepts(reference, q) or key_concepts(reference, set())
    stu = keywords(student)
    matched = [w for w in order if stem(w) in stu]
    missing = [w for w in order if stem(w) not in stu]
    points = []
    if student.strip():
        enc = get_encoder()
        R, S = split_sentences(reference), split_sentences(student)
        sim = enc.encode(R) @ enc.encode(S).T
        points = [R[i] for i in range(len(R)) if sim[i].max() < 0.45]
    else:
        points = split_sentences(reference)
    coverage = len(matched) / max(len(order), 1)
    return matched[:12], missing[:10], points[:4], coverage


def apply_mode(relevance: float, coverage: float, max_marks: float, mode: str) -> float:
    m = MODES[mode]
    if relevance < m["floor"]:
        return 0.0
    frac = min(1.0, (relevance - m["floor"]) / (m["full_at"] - m["floor"])) ** m["gamma"]
    frac *= (1 - m["concept_penalty"]) + m["concept_penalty"] * min(1.0, coverage / 0.7)
    raw = frac * max_marks
    step = 0.5 if max_marks >= 2 else 0.25
    fn = {"up": math.ceil, "down": math.floor, "nearest": round}[m["rounding"]]
    return float(min(max_marks, fn(raw / step - (1e-9 if m["rounding"] == "up" else 0)) * step))


def verdict(frac: float) -> str:
    if frac >= 0.85: return "Excellent"
    if frac >= 0.6: return "Good"
    if frac >= 0.35: return "Partially correct"
    if frac > 0: return "Weak"
    return "Incorrect / not attempted"


def feedback_text(r: QuestionResult) -> str:
    frac = r.marks / r.max_marks if r.max_marks else 0
    if not r.student_answer.strip():
        return "No answer was found for this question. Attempt every question, even briefly."
    parts = []
    if frac >= 0.85:
        parts.append("Accurate and complete answer that matches the expected content.")
    elif frac >= 0.6:
        parts.append("Good answer covering the main idea.")
    elif frac >= 0.35:
        parts.append("Partially correct: the core idea is present but important details are missing.")
    else:
        parts.append("The answer does not match the expected content closely.")
    if r.missing_concepts and frac < 0.95:
        parts.append("Include key terms such as: " + ", ".join(r.missing_concepts[:5]) + ".")
    if r.missing_points and frac < 0.85:
        p = r.missing_points[0]
        parts.append("Missing point: \"" + (p if len(p) < 160 else p[:157] + "...") + "\"")
    if r.features.get("length_ratio", 1) < 0.35 and frac < 0.85:
        parts.append("The answer is much shorter than expected; explain in more detail.")
    return " ".join(parts)


def score_question(number: int, question: str, reference: str, source: str, student: str,
                   max_marks: float, mode: str) -> QuestionResult:
    rel, feats = predict_relevance(question, reference, student)
    matched, missing, points, coverage = concept_analysis(question, reference, student)
    r = QuestionResult(number, question, max_marks, student, reference, source, relevance=round(rel, 4),
                       similarity=round(feats["cos_ref_student"], 4), concept_coverage=round(coverage, 3),
                       matched_concepts=matched, missing_concepts=missing, missing_points=points,
                       features={k: round(v, 4) for k, v in feats.items()})
    rescore(r, mode)
    return r


def rescore(r: QuestionResult | dict, mode: str):
    """Apply a (new) evaluation mode without recomputing OCR or embeddings."""
    get = (lambda k: r[k]) if isinstance(r, dict) else (lambda k: getattr(r, k))
    put = (lambda k, v: r.__setitem__(k, v)) if isinstance(r, dict) else (lambda k, v: setattr(r, k, v))
    marks = apply_mode(get("relevance"), get("concept_coverage"), get("max_marks"), mode)
    put("marks", marks)
    put("percentage", round(100 * marks / get("max_marks"), 1) if get("max_marks") else 0.0)
    put("verdict", verdict(marks / get("max_marks") if get("max_marks") else 0))
    if isinstance(r, QuestionResult):
        r.feedback = feedback_text(r)
    else:
        tmp = QuestionResult(**{k: r[k] for k in QuestionResult.__dataclass_fields__})
        r["feedback"] = feedback_text(tmp)
    return r


def overall_feedback(results: list[dict], mode: str) -> str:
    total = sum(q["marks"] for q in results); mx = sum(q["max_marks"] for q in results) or 1
    pct = 100 * total / mx
    strong = [f"Q{q['number']}" for q in results if q["percentage"] >= 75]
    weak = [f"Q{q['number']}" for q in results if q["percentage"] < 40]
    if pct >= 85: s = "Outstanding performance with consistently accurate answers."
    elif pct >= 70: s = "Very good performance; most answers are accurate."
    elif pct >= 50: s = "Satisfactory performance; several answers need more detail."
    elif pct >= 35: s = "Below average; key concepts are missing in many answers."
    else: s = "Needs significant improvement; revise the core concepts of this paper."
    if strong: s += f" Strong answers: {', '.join(strong)}."
    if weak: s += f" Focus on: {', '.join(weak)}."
    s += f" Evaluated in {MODES[mode]['label']} mode."
    return s
