"""Feature extraction for answer scoring.

For each (question, reference answer, student answer) triple we compute semantic
features from the BERT encoder and lexical features that stay robust when OCR
introduces spelling errors. The same function is used for training (ml/scoring)
and for live evaluation, so both always see identical features.
"""
from __future__ import annotations

import math
import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, HashingVectorizer

from app.core.semantic import SentenceEncoder, split_sentences

FEATURE_NAMES = [
    "cos_ref_student",          # BERT cosine: whole reference vs whole student answer
    "cos_ref_student_demoted",  # same after removing words copied from the question
    "cos_question_student",     # relevance of the answer to the question
    "ref_coverage",             # mean over reference sentences of best-matching student sentence
    "student_precision",        # mean over student sentences of best-matching reference sentence
    "keyword_recall",           # share of reference keywords (stemmed) found in the answer
    "keyword_precision",        # share of answer keywords that are in the reference
    "char_ngram_cos",           # character 3-5 gram cosine (tolerant to OCR misspellings)
    "bigram_overlap",           # share of reference word bigrams present in the answer
    "length_ratio",             # student length / reference length (capped)
    "log_student_len",
    "cos_x_coverage",           # interaction term
]

_hv = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2 ** 18, alternate_sign=False, norm="l2")
_WORD = re.compile(r"[a-z0-9]+")


def stem(w: str) -> str:
    for suf in ("ational", "ization", "fulness", "ousness", "iveness", "ations", "ation", "ments", "ment",
                "ingly", "ness", "ings", "ing", "ies", "ied", "ers", "ed", "es", "ly", "er", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def keywords(text: str, exclude: set[str] | None = None) -> set[str]:
    exclude = exclude or set()
    return {stem(w) for w in words(text) if w not in ENGLISH_STOP_WORDS and len(w) > 2} - exclude


def demote(text: str, question: str) -> str:
    q = {stem(w) for w in words(question)}
    kept = [w for w in words(text) if stem(w) not in q]
    return " ".join(kept) if kept else text


def _bigrams(ws: list[str]) -> set[tuple[str, str]]:
    ws = [stem(w) for w in ws if w not in ENGLISH_STOP_WORDS]
    return set(zip(ws, ws[1:]))


def extract_features(encoder: SentenceEncoder, question: str, reference: str, student: str) -> np.ndarray:
    student = student or ""
    ref_sents, stu_sents = split_sentences(reference), split_sentences(student)
    texts = [reference, student, question, demote(reference, question), demote(student, question)]
    emb = encoder.encode(texts + ref_sents + stu_sents)
    r, s, q, rd, sd = emb[:5]
    R = emb[5:5 + len(ref_sents)]
    S = emb[5 + len(ref_sents):]
    sim = R @ S.T
    coverage = float(sim.max(1).mean())
    precision = float(sim.max(0).mean())

    qk = {stem(w) for w in words(question)}
    rk, sk = keywords(reference, qk), keywords(student, qk)
    if not rk:
        rk = keywords(reference)
    kw_recall = len(rk & sk) / max(len(rk), 1)
    kw_prec = len(rk & sk) / max(len(sk), 1)

    hv = _hv.transform([reference.lower(), student.lower()])
    char_cos = float((hv[0].multiply(hv[1])).sum())
    rb, sb = _bigrams(words(reference)), _bigrams(words(student))
    bigram = len(rb & sb) / max(len(rb), 1)
    ls, lr = len(words(student)), max(len(words(reference)), 1)

    cos = float(r @ s)
    if not student.strip():
        return np.zeros(len(FEATURE_NAMES), np.float32)
    return np.array([
        cos, float(rd @ sd), float(q @ s), coverage, precision, kw_recall, kw_prec,
        char_cos, bigram, min(ls / lr, 3.0), math.log1p(ls), cos * coverage,
    ], np.float32)
