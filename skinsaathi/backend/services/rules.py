"""Rule engine: turns the model's predicted class plus questionnaire red flags into
an urgency level. Plain code, not a learned model, so every output is traceable to a
rule (PLAN.md section 5).

Two things this module must never do, enforced by backend/tests/test_rules.py:
  - lower the urgency level because of a questionnaire answer (history only raises it)
  - output level 0 ("monitor at home") for mel, bcc, scc or akiec, at any confidence
"""
from dataclasses import dataclass

MAX_URGENCY = 3

# Baseline urgency from the model's predicted class alone, before questionnaire answers.
BASELINE_URGENCY = {
    "MEL": 3,
    "SCC": 2,
    "BCC": 2,
    "ACK": 2,
    "NEV": 0,
    "SEK": 0,
    "ABSTAIN": 2,  # D14: not a trained class, but the pipeline must still assign urgency
}

# The four history red flags from PLAN.md section 5. Other questionnaire answers
# (age, sun exposure, duration) are context only and do not move the urgency level (D14).
RED_FLAGS = ("recent_change", "bleeding_or_not_healing", "rapid_growth", "cancer_history")

URGENCY_TEXT_EN = {
    0: "Monitor. Recheck if it changes.",
    1: "See a doctor routinely (within about a month).",
    2: "See a dermatologist soon (within about 2 weeks).",
    3: "See a dermatologist as soon as possible.",
}


@dataclass(frozen=True)
class UrgencyResult:
    level: int
    text_en: str
    baseline: int
    adjustment: int
    reasons: tuple


def compute_urgency(predicted_class: str, red_flags: dict) -> UrgencyResult:
    """red_flags: a dict with some/all of the keys in RED_FLAGS mapped to booleans.

    Adjustment: 0 flags -> +0, 1 flag -> +1, 2 or more -> +2, capped at MAX_URGENCY.
    """
    if predicted_class not in BASELINE_URGENCY:
        raise ValueError(f"unknown predicted_class {predicted_class!r}")

    baseline = BASELINE_URGENCY[predicted_class]
    flagged = [name for name in RED_FLAGS if red_flags.get(name)]
    adjustment = 0 if not flagged else (1 if len(flagged) == 1 else 2)
    level = min(baseline + adjustment, MAX_URGENCY)

    reasons = [f"baseline {baseline} for predicted class {predicted_class}"]
    if flagged:
        reasons.append(f"+{adjustment} for red flag(s): {', '.join(flagged)}")

    return UrgencyResult(level=level, text_en=URGENCY_TEXT_EN[level], baseline=baseline,
                          adjustment=adjustment, reasons=tuple(reasons))
