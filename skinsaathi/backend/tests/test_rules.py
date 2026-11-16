from itertools import combinations, product

import pytest

from rules import BASELINE_URGENCY, MAX_URGENCY, RED_FLAGS, compute_urgency

NEVER_MONITOR_AT_HOME = {"MEL", "BCC", "SCC", "ACK"}

ALL_FLAG_COMBOS = [
    dict.fromkeys(combo, True)
    for r in range(len(RED_FLAGS) + 1)
    for combo in combinations(RED_FLAGS, r)
]


def test_unknown_class_rejected():
    with pytest.raises(ValueError):
        compute_urgency("NOT_A_CLASS", {})


@pytest.mark.parametrize("predicted_class", BASELINE_URGENCY.keys())
def test_no_flags_gives_baseline(predicted_class):
    result = compute_urgency(predicted_class, {})
    assert result.level == BASELINE_URGENCY[predicted_class]


@pytest.mark.parametrize("predicted_class", NEVER_MONITOR_AT_HOME)
def test_cancer_or_premalignant_never_monitor_at_home(predicted_class):
    for flags in ALL_FLAG_COMBOS:
        result = compute_urgency(predicted_class, flags)
        assert result.level > 0, f"{predicted_class} with flags {flags} came out at level 0"


@pytest.mark.parametrize("predicted_class", BASELINE_URGENCY.keys())
def test_history_never_lowers_urgency(predicted_class):
    """No red flag, or any combination of red flags, may reduce the level below baseline."""
    baseline = BASELINE_URGENCY[predicted_class]
    for flags in ALL_FLAG_COMBOS:
        result = compute_urgency(predicted_class, flags)
        assert result.level >= baseline


@pytest.mark.parametrize("predicted_class", BASELINE_URGENCY.keys())
def test_more_flags_never_lowers_urgency(predicted_class):
    """Adding a red flag to an existing set of flags never decreases the level."""
    for a, b in product(ALL_FLAG_COMBOS, ALL_FLAG_COMBOS):
        if set(a) <= set(b):  # b has every flag a has, plus maybe more
            level_a = compute_urgency(predicted_class, a).level
            level_b = compute_urgency(predicted_class, b).level
            assert level_b >= level_a


@pytest.mark.parametrize("predicted_class", BASELINE_URGENCY.keys())
def test_level_is_always_in_range(predicted_class):
    for flags in ALL_FLAG_COMBOS:
        result = compute_urgency(predicted_class, flags)
        assert 0 <= result.level <= MAX_URGENCY


def test_unknown_questionnaire_keys_are_ignored():
    result = compute_urgency("NEV", {"recent_change": True, "some_future_question": True})
    assert result.level == 1  # one real red flag -> +1 from baseline 0


def test_two_or_more_flags_add_two_not_more():
    result = compute_urgency("NEV", {"recent_change": True, "bleeding_or_not_healing": True,
                                     "rapid_growth": True, "cancer_history": True})
    assert result.adjustment == 2


def test_reasons_mention_each_flagged_name():
    result = compute_urgency("NEV", {"recent_change": True, "rapid_growth": True})
    assert any("recent_change" in reason and "rapid_growth" in reason for reason in result.reasons)
