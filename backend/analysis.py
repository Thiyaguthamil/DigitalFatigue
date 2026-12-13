"""Dataset analysis: normalization bounds, fatigue indices, tiers, EDA stats."""

from __future__ import annotations

import math

import numpy as np

from .constants import (
    TIER3_COLORS,
    TIER3_DESCRIPTIONS,
    TIER3_LABELS,
    TIER5_COLORS,
    TIER5_DESCRIPTIONS,
    TIER5_LABELS,
    get_feature_specs,
)
from .data import load_raw_rows

_analysis_cache: dict[str, dict] = {}


def compute_min_max_bounds(features_list, specs):
    bounds = {}
    for spec in specs:
        key = spec["key"]
        values = [f[key] for f in features_list if key in f]
        if values:
            mn = min(values)
            mx = max(values)
        else:
            mn, mx = 0.0, 1.0
        bounds[key] = {
            "min": float(mn) if math.isfinite(mn) else 0.0,
            "max": float(mx) if math.isfinite(mx) else 1.0,
        }
    return bounds


def min_max_scale(value: float, bound) -> float:
    span = bound["max"] - bound["min"]
    if span <= 1e-12:
        return 0.0
    return (value - bound["min"]) / span


def compute_fatigue_index(features, specs, bounds) -> float:
    score = 0.0
    for spec in specs:
        scaled = min_max_scale(features.get(spec["key"], 0.0), bounds[spec["key"]])
        score += scaled if spec["direction"] == "strain" else -scaled
    return score


def assign_fixed_cut_bin(value, min_val, max_val, labels):
    bins = len(labels)
    span = max_val - min_val
    if span <= 1e-12:
        return labels[0]
    normalized = (value - min_val) / span
    idx = int(math.floor(normalized * bins))
    idx = max(0, min(bins - 1, idx))
    return labels[idx]


def compute_box_plot_stats(values):
    if not values:
        return {
            "min": 0, "whiskerLow": 0, "q1": 0, "median": 0, "q3": 0,
            "whiskerHigh": 0, "max": 0, "mean": 0, "iqr": 0,
            "outliers": [], "count": 0,
        }

    arr = sorted(float(v) for v in values)
    n = len(arr)

    def quantile(p):
        pos = (n - 1) * p
        base = int(math.floor(pos))
        rest = pos - base
        if base + 1 < n:
            return arr[base] + rest * (arr[base + 1] - arr[base])
        return arr[base]

    q1 = quantile(0.25)
    median = quantile(0.5)
    q3 = quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    whisker_low = arr[-1]
    whisker_high = arr[0]
    outliers = []
    for v in arr:
        if v < lower_fence or v > upper_fence:
            outliers.append(v)
        else:
            if v < whisker_low:
                whisker_low = v
            if v > whisker_high:
                whisker_high = v

    mean = sum(arr) / n
    return {
        "min": arr[0],
        "whiskerLow": whisker_low,
        "q1": q1,
        "median": median,
        "q3": q3,
        "whiskerHigh": whisker_high,
        "max": arr[-1],
        "mean": mean,
        "iqr": iqr,
        "outliers": outliers,
        "count": n,
    }


def compute_correlation_matrix(records, specs):
    keys = [s["key"] for s in specs]
    m = len(keys)

    if records:
        data = np.array(
            [[float(r["features"][k]) for k in keys] for r in records], dtype=float
        )
        means = data.mean(axis=0)
        centered = data - means
        stds = np.sqrt((centered ** 2).sum(axis=0))
    else:
        centered = np.zeros((0, m))
        stds = np.zeros(m)

    matrix = [[0.0] * m for _ in range(m)]
    for a in range(m):
        matrix[a][a] = 1.0
        for b in range(a + 1, m):
            cov = float((centered[:, a] * centered[:, b]).sum()) if records else 0.0
            denom = float(stds[a] * stds[b])
            r = cov / denom if denom > 1e-12 else 0.0
            matrix[a][b] = r
            matrix[b][a] = r

    return {
        "featureKeys": keys,
        "featureLabels": [s["shortLabel"] for s in specs],
        "matrix": matrix,
    }


def _build_group_breakdown(records, key_name):
    groups = {}
    for r in records:
        label = r.get(key_name) or "Unknown"
        entry = groups.setdefault(label, {"count": 0, "fatigueSum": 0.0, "highRiskCount": 0})
        entry["count"] += 1
        entry["fatigueSum"] += r["fatigueIndex5"]
        if r["fatigueTier5"] in ("High", "Very High"):
            entry["highRiskCount"] += 1

    items = [
        {
            "label": label,
            "count": stats["count"],
            "avgFatigueIndex": stats["fatigueSum"] / stats["count"],
            "highRiskPct": (stats["highRiskCount"] / stats["count"]) * 100.0,
        }
        for label, stats in groups.items()
    ]
    items.sort(key=lambda x: x["count"], reverse=True)
    return items[:8]


def analyze_raw_dataset(dataset_id: str):
    features9, features12 = get_feature_specs(dataset_id)
    rows = load_raw_rows(dataset_id)

    intermediate = []
    for i, row in enumerate(rows):
        feature_vals = {}
        valid = True
        for spec in features12:
            raw = row.get(spec["key"])
            try:
                num = float(raw)
            except (TypeError, ValueError):
                valid = False
                break
            if not math.isfinite(num):
                valid = False
                break
            feature_vals[spec["key"]] = num
        if not valid:
            continue

        try:
            rec_id = int(float(row.get("id", 0) or 0))
        except (TypeError, ValueError):
            rec_id = 0
        if rec_id == 0:
            rec_id = i + 1

        try:
            age = float(row.get("age", 0) or 0)
        except (TypeError, ValueError):
            age = 0

        if dataset_id == "data2":
            name = row.get("name") or f"Subject #{rec_id}"
            group_label = row.get("school_grade") or "Unknown"
            category_label = row.get("phone_usage_purpose") or "General"
            region_label = row.get("location") or "Unknown"
            total_spent = (
                feature_vals["daily_usage_hours"]
                + feature_vals["screen_time_before_bed"]
                + feature_vals["time_on_social_media"]
            ) * 60.0
        else:
            name = f"Participant #{rec_id}"
            group_label = row.get("daily_role") or "Unknown"
            category_label = row.get("device_type") or "Device"
            region_label = row.get("region") or "Unknown"
            total_spent = feature_vals["device_hours_per_day"] * 60.0 + feature_vals["social_media_mins"]

        intermediate.append(
            {
                "id": rec_id,
                "name": name,
                "age": age,
                "gender": row.get("gender") or "Unknown",
                "groupLabel": group_label,
                "categoryLabel": category_label,
                "regionLabel": region_label,
                "features": feature_vals,
                "totalSpentMinutes": total_spent,
                "raw": row,
            }
        )

    bounds9 = compute_min_max_bounds([x["features"] for x in intermediate], features9)
    bounds12 = compute_min_max_bounds([x["features"] for x in intermediate], features12)

    idx5_arr = []
    idx3_arr = []
    min5 = math.inf
    max5 = -math.inf
    min3 = math.inf
    max3 = -math.inf

    for item in intermediate:
        f5 = compute_fatigue_index(item["features"], features9, bounds9)
        f3 = compute_fatigue_index(item["features"], features12, bounds12)
        idx5_arr.append(f5)
        idx3_arr.append(f3)
        min5 = min(min5, f5)
        max5 = max(max5, f5)
        min3 = min(min3, f3)
        max3 = max(max3, f3)

    records = []
    for idx, item in enumerate(intermediate):
        fatigue_index5 = idx5_arr[idx]
        fatigue_index3 = idx3_arr[idx]
        tier5 = assign_fixed_cut_bin(fatigue_index5, min5, max5, TIER5_LABELS)
        tier3 = assign_fixed_cut_bin(fatigue_index3, min3, max3, TIER3_LABELS)
        records.append(
            {
                **item,
                "fatigueIndex5": fatigue_index5,
                "fatigueTier5": tier5,
                "fatigueDescription5": TIER5_DESCRIPTIONS[tier5],
                "fatigueIndex3": fatigue_index3,
                "fatigueTier3": tier3,
                "totalSpentMinutes": item["totalSpentMinutes"],
            }
        )

    counts5 = {t: 0 for t in TIER5_LABELS}
    counts3 = {t: 0 for t in TIER3_LABELS}
    sum_fatigue = 0.0
    sum_screen = 0.0
    sum_sleep = 0.0
    high_risk = 0

    for r in records:
        counts5[r["fatigueTier5"]] += 1
        counts3[r["fatigueTier3"]] += 1
        sum_fatigue += r["fatigueIndex5"]
        if dataset_id == "data2":
            sum_screen += r["features"]["daily_usage_hours"]
        else:
            sum_screen += r["features"]["device_hours_per_day"]
        sum_sleep += r["features"]["sleep_hours"]
        if r["fatigueTier5"] in ("High", "Very High"):
            high_risk += 1

    total = max(1, len(records))

    tier_counts5 = [
        {
            "tier": t,
            "description": TIER5_DESCRIPTIONS[t],
            "count": counts5[t],
            "percentage": (counts5[t] / total) * 100.0,
            "color": TIER5_COLORS[t],
        }
        for t in TIER5_LABELS
    ]
    tier_counts3 = [
        {
            "tier": t,
            "description": TIER3_DESCRIPTIONS[t],
            "count": counts3[t],
            "percentage": (counts3[t] / total) * 100.0,
            "color": TIER3_COLORS[t],
        }
        for t in TIER3_LABELS
    ]

    bundle = {
        "datasetId": dataset_id,
        "datasetName": "Student Digital Wellness Cohort" if dataset_id == "data2" else "General Population Cohort",
        "datasetSubtitle": (
            "Primary model7 & model6 cohort (teen digital usage, sleep, anxiety, social habits)"
            if dataset_id == "data2"
            else "Extended adult cohort (daily device exposure, notifications, sleep quality, stress)"
        ),
        "sourceFile": "Data2.csv" if dataset_id == "data2" else "Data1.csv",
        "records": records,
        "features9": features9,
        "features12": features12,
        "bounds9": bounds9,
        "bounds12": bounds12,
        "cutBounds5": {"min": float(min5), "max": float(max5)},
        "cutBounds3": {"min": float(min3), "max": float(max3)},
        "tierCounts5": tier_counts5,
        "tierCounts3": tier_counts3,
        "boxPlotMinutes": compute_box_plot_stats([r["totalSpentMinutes"] for r in records]),
        "correlation9": compute_correlation_matrix(records, features9),
        "correlation12": compute_correlation_matrix(records, features12),
        "demographicByGroup": _build_group_breakdown(records, "groupLabel"),
        "demographicByCategory": _build_group_breakdown(records, "categoryLabel"),
        "summaryStats": {
            "totalRows": len(records),
            "meanFatigueIndex": sum_fatigue / total,
            "meanScreenHours": sum_screen / total,
            "meanSleepHours": sum_sleep / total,
            "highRiskSharePct": (high_risk / total) * 100.0,
        },
    }
    return bundle


def get_analysis(dataset_id: str):
    if dataset_id not in _analysis_cache:
        _analysis_cache[dataset_id] = analyze_raw_dataset(dataset_id)
    return _analysis_cache[dataset_id]
