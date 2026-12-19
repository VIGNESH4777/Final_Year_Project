from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class QuestionIn(BaseModel):
    number: int = Field(ge=1, le=99)
    question: str = Field(min_length=3)
    max_marks: float = Field(default=5, gt=0, le=100)
    reference_answer: str | None = None
    reference_source: Literal["teacher", "api", "scrape", "auto"] = "auto"


class ExamIn(BaseModel):
    title: str = Field(min_length=2, max_length=200)
    subject: str = ""
    questions: list[QuestionIn] = Field(min_length=1, max_length=50)


class ExamOut(ExamIn):
    id: int


class ReferenceRequest(BaseModel):
    question: str = Field(min_length=3)
    source: Literal["api", "scrape", "auto"] = "auto"


class ScoreTextRequest(BaseModel):
    """Score typed text directly (no OCR) - useful for testing the semantic model."""
    question: str
    reference_answer: str
    student_answer: str
    max_marks: float = 5
    mode: Literal["easy", "moderate", "strict"] = "moderate"
