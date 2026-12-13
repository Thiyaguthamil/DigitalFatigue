"""Shared constants: fatigue tiers and feature specifications.

Keys are camelCase so the JSON payload matches the original frontend contract.
"""

from __future__ import annotations

import copy

TIER5_LABELS = ["Very Low", "Low", "Medium", "High", "Very High"]
TIER3_LABELS = ["Low", "Medium", "High"]

TIER5_DESCRIPTIONS = {
    "Very Low": "Very Relaxed / Well Rested",
    "Low": "Slightly Tired",
    "Medium": "Moderately Fatigued",
    "High": "Tired / Struggling",
    "Very High": "Exhausted / Burnt Out",
}

TIER3_DESCRIPTIONS = {
    "Low": "Low Digital Strain",
    "Medium": "Moderate Digital Fatigue",
    "High": "Elevated Burnout Risk",
}

TIER5_COLORS = {
    "Very Low": "#16A34A",
    "Low": "#0284C7",
    "Medium": "#D97706",
    "High": "#EA580C",
    "Very High": "#DC2626",
}

TIER3_COLORS = {
    "Low": "#16A34A",
    "Medium": "#D97706",
    "High": "#DC2626",
}


def _spec(key, label, short_label, unit, min_v, max_v, step, default, direction, description):
    return {
        "key": key,
        "label": label,
        "shortLabel": short_label,
        "unit": unit,
        "min": min_v,
        "max": max_v,
        "step": step,
        "defaultValue": default,
        "direction": direction,
        "description": description,
    }


DATA2_FEATURES_9 = [
    _spec("daily_usage_hours", "Daily Usage Hours", "Daily Usage", "hrs/day", 0, 14, 0.1, 5.0, "strain", "Total active smartphone and screen hours per day"),
    _spec("screen_time_before_bed", "Screen Time Before Bed", "Bedtime Screen", "hrs", 0, 5, 0.1, 1.0, "strain", "Pre-sleep screen exposure window"),
    _spec("sleep_hours", "Sleep Hours", "Sleep", "hrs/night", 3, 12, 0.1, 6.5, "protective", "Average nightly restorative sleep duration"),
    _spec("phone_checks_per_day", "Phone Checks Per Day", "Phone Checks", "checks", 0, 200, 1, 85, "strain", "Frequency of daily device pickups and unlocks"),
    _spec("anxiety_level", "Anxiety Level", "Anxiety", "/ 10", 1, 10, 1, 5, "strain", "Self-reported cognitive anxiety rating"),
    _spec("depression_level", "Depression Level", "Depression", "/ 10", 1, 10, 1, 5, "strain", "Self-reported mood depletion score"),
    _spec("addiction_level", "Addiction Level", "Addiction", "/ 10", 1, 10, 0.1, 7.0, "strain", "Compulsive digital engagement severity"),
    _spec("time_on_social_media", "Time on Social Media", "Social Media", "hrs/day", 0, 8, 0.1, 2.5, "strain", "Daily hours spent on social platforms"),
    _spec("exercise_hours", "Exercise Hours", "Exercise", "hrs/day", 0, 5, 0.1, 1.0, "protective", "Physical activity mitigating digital strain"),
]

DATA2_EXTRA_3 = [
    _spec("academic_performance", "Academic Performance", "Academics", "/ 100", 40, 100, 1, 75, "protective", "Academic standing index included in 12-feature models"),
    _spec("self_esteem", "Self Esteem", "Self Esteem", "/ 10", 1, 10, 1, 6, "protective", "Psychological resilience and self-regard rating"),
    _spec("family_communication", "Family Communication", "Family Comm", "/ 10", 1, 10, 1, 6, "protective", "Offline household support quality"),
]

DATA1_FEATURES_9 = [
    _spec("device_hours_per_day", "Device Hours Per Day", "Device Hours", "hrs/day", 0, 16, 0.1, 6.5, "strain", "Total daily connected device screen time"),
    _spec("notifications_per_day", "Notifications Per Day", "Notifications", "alerts", 0, 800, 5, 260, "strain", "Daily attention interruptions across devices"),
    _spec("sleep_hours", "Sleep Hours", "Sleep", "hrs/night", 3, 12, 0.1, 7.2, "protective", "Average nightly sleep duration"),
    _spec("phone_unlocks", "Phone Unlocks Per Day", "Phone Unlocks", "unlocks", 0, 300, 1, 110, "strain", "Frequency of device unlock checks per day"),
    _spec("anxiety_score", "Anxiety Score", "Anxiety", "pts", 0, 25, 0.5, 7.0, "strain", "Measured anxiety intensity score"),
    _spec("depression_score", "Depression Score", "Depression", "pts", 0, 25, 0.5, 7.0, "strain", "Measured mood strain index"),
    _spec("digital_dependence_score", "Digital Dependence Score", "Dependence", "pts", 0, 100, 0.5, 35.0, "strain", "Composite digital habit dependence rating"),
    _spec("social_media_mins", "Social Media Minutes", "Social Mins", "min/day", 0, 600, 5, 140, "strain", "Minutes per day spent on social media feeds"),
    _spec("physical_activity_days", "Physical Activity Days", "Active Days", "days/wk", 0, 7, 1, 3, "protective", "Weekly physical exercise frequency"),
]

DATA1_EXTRA_3 = [
    _spec("sleep_quality", "Sleep Quality Index", "Sleep Quality", "/ 5", 1, 5, 0.1, 3.0, "protective", "Subjective restorative sleep quality"),
    _spec("happiness_score", "Happiness Score", "Happiness", "/ 10", 0, 10, 0.1, 7.0, "protective", "Reported subjective well-being rating"),
    _spec("focus_score", "Focus Score", "Focus", "/ 100", 0, 100, 1, 50, "protective", "Sustained cognitive attention capacity"),
]


def get_feature_specs(dataset_id: str):
    """Return deep copies of (features9, features12) for a dataset."""
    if dataset_id == "data2":
        f9 = DATA2_FEATURES_9
        extra = DATA2_EXTRA_3
    elif dataset_id == "data1":
        f9 = DATA1_FEATURES_9
        extra = DATA1_EXTRA_3
    else:
        raise ValueError(f"Unknown dataset id: {dataset_id}")
    features9 = copy.deepcopy(f9)
    features12 = copy.deepcopy(f9) + copy.deepcopy(extra)
    return features9, features12
