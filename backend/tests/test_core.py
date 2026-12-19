"""Unit tests for text processing and adaptive scoring (no OCR needed).

Run from backend/:  python -m pytest -q
"""
import pytest

from app.core.scoring import MODES, apply_mode, verdict
from app.core.text_processing import SpellCorrector, fix_marker, segment_answers


def test_marker_ocr_confusions():
    assert fix_marker("Q/. Overfitting") == "Q1. Overfitting"
    assert fix_marker("QI) text") == "Q1) text"
    assert fix_marker("Quick sort is fast") == "Quick sort is fast"


def test_segmentation_basic():
    text = "Name: A\nQ1. first answer\ncontinues here\nQ2) second\n1. a list item\nQ3: third"
    out = segment_answers(text, [1, 2, 3])
    assert out[1] == "first answer continues here"
    assert out[2].startswith("second") and "list item" in out[2]
    assert out[3] == "third"


def test_misread_question_number_goes_to_next_question():
    out = segment_answers("Q1. one\nQ2. two\nQ3. three\nQ9. four", [1, 2, 3, 4])
    assert out[4] == "four"


def test_segmentation_single_question_without_marker():
    assert segment_answers("just the answer", [1]) == {1: "just the answer"}


def test_missing_answer_is_empty():
    assert segment_answers("Q1. only one", [1, 2])[2] == ""


def test_spell_correction_prefers_exam_vocabulary():
    s = SpellCorrector("gradient descent backpropagation")
    assert s.correct("gradiant descnet") == "gradient descent"
    assert s.correct("Name: Arjun Kumar") == "Name: Arjun Kumar"  # names untouched


@pytest.mark.parametrize("rel", [0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
def test_modes_are_ordered(rel):
    easy, mod, strict = (apply_mode(rel, 0.5, 10, m) for m in ("easy", "moderate", "strict"))
    assert easy >= mod >= strict


def test_mode_bounds():
    for m in MODES:
        assert apply_mode(0.0, 0, 5, m) == 0
        assert apply_mode(1.0, 1.0, 5, m) == 5
        assert apply_mode(0.6, 0.5, 5, m) % 0.5 == 0  # half-mark steps


def test_strict_penalises_missing_concepts():
    assert apply_mode(0.85, 0.1, 10, "strict") < apply_mode(0.85, 0.9, 10, "strict")


def test_verdicts():
    assert verdict(0.9) == "Excellent" and verdict(0) == "Incorrect / not attempted"


def test_fragment_merging_without_false_merges():
    s = SpellCorrector("overfitting supervised labelled model gradient")
    assert s.correct("overf tting is when a model") == "overfitting is when a model"
    assert s.correct("uses 1 abelled data") == "uses labelled data"
    assert s.correct("the gradient of the loss") == "the gradient of the loss"
