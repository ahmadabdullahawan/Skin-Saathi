import pytest
from pydantic import ValidationError

from questionnaire import extract_red_flags, load_questionnaire, QuestionnaireAnswers
from rules import RED_FLAGS

VALID_ANSWERS = {
    "recent_change": True,
    "bleeding_or_not_healing": False,
    "rapid_growth": False,
    "itch_or_hurt": True,
    "duration": "1_to_6_months",
    "cancer_history": False,
    "age_group": "30_to_50",
    "sun_exposure": True,
}


def test_content_loads_and_has_questions():
    questionnaire = load_questionnaire("en")
    assert questionnaire["language"] == "en"
    assert len(questionnaire["questions"]) >= 7


def test_every_question_id_is_unique():
    ids = [q["id"] for q in load_questionnaire("en")["questions"]]
    assert len(ids) == len(set(ids))


def test_red_flags_in_content_match_rule_engine_exactly():
    """If this drifts, either the content file or rules.RED_FLAGS was edited alone."""
    flagged_ids = {q["id"] for q in load_questionnaire("en")["questions"] if q["red_flag"]}
    assert flagged_ids == set(RED_FLAGS)


def test_valid_answers_parse():
    answers = QuestionnaireAnswers(**VALID_ANSWERS)
    assert answers.recent_change is True
    assert answers.duration == "1_to_6_months"


def test_missing_field_is_rejected():
    incomplete = dict(VALID_ANSWERS)
    del incomplete["recent_change"]
    with pytest.raises(ValidationError):
        QuestionnaireAnswers(**incomplete)


def test_invalid_choice_is_rejected():
    bad = dict(VALID_ANSWERS, duration="2_years")
    with pytest.raises(ValidationError):
        QuestionnaireAnswers(**bad)


def test_extract_red_flags_returns_only_rule_engine_fields():
    answers = QuestionnaireAnswers(**VALID_ANSWERS)
    flags = extract_red_flags(answers)
    assert set(flags) == set(RED_FLAGS)
    assert flags["recent_change"] is True
    assert flags["cancer_history"] is False


def test_extract_red_flags_feeds_compute_urgency_directly():
    from rules import compute_urgency

    answers = QuestionnaireAnswers(**dict(VALID_ANSWERS, recent_change=True, rapid_growth=True))
    result = compute_urgency("NEV", extract_red_flags(answers))
    assert result.adjustment == 2  # two red flags: recent_change + rapid_growth
