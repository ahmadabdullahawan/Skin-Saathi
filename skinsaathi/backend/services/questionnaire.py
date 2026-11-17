"""Loads the questionnaire content and validates answers against it.

The content file (backend/content/questionnaire_<lang>.json) is the single source of
truth for question text and IDs. This module derives the answer schema from it rather
than hardcoding field names a second time, so content and validation cannot drift apart.
The four PLAN.md red flags must still match rules.RED_FLAGS exactly; test_questionnaire.py
checks that on every run.
"""
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, create_model

from rules import RED_FLAGS

CONTENT_DIR = Path(__file__).resolve().parent.parent / "content"


def load_questionnaire(lang: str = "en") -> dict:
    path = CONTENT_DIR / f"questionnaire_{lang}.json"
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _field_type(question: dict):
    if question["type"] == "boolean":
        return bool
    if question["type"] == "choice":
        values = tuple(opt["value"] for opt in question["options"])
        return Literal[values]
    raise ValueError(f"unknown question type {question['type']!r} for {question['id']!r}")


def build_answers_model(lang: str = "en") -> type[BaseModel]:
    """Builds a pydantic model with one required field per question ID."""
    questionnaire = load_questionnaire(lang)
    fields = {q["id"]: (_field_type(q), ...) for q in questionnaire["questions"]}
    return create_model("QuestionnaireAnswers", **fields)


QuestionnaireAnswers = build_answers_model("en")


def extract_red_flags(answers: BaseModel) -> dict:
    """Pulls just the rule-engine red flags out of a validated answers model."""
    return {name: getattr(answers, name) for name in RED_FLAGS}
