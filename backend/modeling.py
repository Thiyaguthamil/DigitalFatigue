"""Model training, evaluation, ROC/PR curves, and single-profile inference.

Uses scikit-learn but emits the same JSON contract as the original browser
implementation so the React frontend renders unchanged.
"""

from __future__ import annotations

import math
import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .analysis import compute_fatigue_index, get_analysis, min_max_scale
from .constants import (
    TIER3_COLORS,
    TIER3_DESCRIPTIONS,
    TIER3_LABELS,
    TIER5_COLORS,
    TIER5_DESCRIPTIONS,
    TIER5_LABELS,
)

VALID_MODES = ("model7_5tier", "model6_3tier")

_bundle_cache: dict[tuple[str, str], dict] = {}
_artifact_cache: dict[tuple[str, str], dict] = {}


def _evaluate_predictions(y_true, y_pred, labels):
    k = len(labels)
    matrix = [[0] * k for _ in range(k)]
    correct = 0
    for t, p in zip(y_true, y_pred):
        ti, pi = int(t), int(p)
        matrix[ti][pi] += 1
        if ti == pi:
            correct += 1

    total = len(y_true)
    sum_prec = sum_rec = sum_f1 = 0.0
    active = 0
    for c in range(k):
        tp = matrix[c][c]
        fp = fn = 0
        for r in range(k):
            if r != c:
                fp += matrix[r][c]
                fn += matrix[c][r]
        if tp + fn == 0 and tp + fp == 0:
            continue
        active += 1
        prec = tp / (tp + fp) if tp + fp > 0 else 0.0
        rec = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        sum_prec += prec
        sum_rec += rec
        sum_f1 += f1

    denom = max(1, active)
    return {
        "accuracy": (correct / total) if total > 0 else 0.0,
        "macroF1": sum_f1 / denom,
        "macroPrecision": sum_prec / denom,
        "macroRecall": sum_rec / denom,
        "confusionMatrix": {
            "labels": list(labels),
            "matrix": matrix,
            "total": total,
        },
    }


def _downsample(arr, max_pts=45):
    if len(arr) <= max_pts:
        return arr
    out = [arr[0]]
    step = (len(arr) - 2) / (max_pts - 2)
    for i in range(1, max_pts - 1):
        out.append(arr[int(math.floor(i * step + 0.5))])
    out.append(arr[-1])
    return out


def _compute_roc_and_pr(y_true, probs, labels, colors):
    roc_curves = []
    pr_curves = []

    for c in range(len(labels)):
        pairs = [
            {"score": float(probs[i][c]), "isPos": 1 if int(label_idx) == c else 0}
            for i, label_idx in enumerate(y_true)
        ]
        pairs.sort(key=lambda p: p["score"], reverse=True)

        total_pos = sum(p["isPos"] for p in pairs)
        total_neg = len(pairs) - total_pos
        color = colors.get(labels[c], "#2563EB")

        if total_pos == 0 or total_neg == 0:
            roc_curves.append(
                {
                    "label": labels[c],
                    "auc": 0.5,
                    "color": color,
                    "points": [{"fpr": 0, "tpr": 0}, {"fpr": 1, "tpr": 1}],
                }
            )
            pr_curves.append(
                {
                    "label": labels[c],
                    "averagePrecision": 0.0,
                    "color": color,
                    "points": [{"recall": 0, "precision": 1}, {"recall": 1, "precision": 0}],
                }
            )
            continue

        roc_pts = [{"fpr": 0.0, "tpr": 0.0}]
        pr_pts = [{"recall": 0.0, "precision": 1.0}]

        tp = fp = 0
        ap = 0.0
        prev_recall = 0.0

        for i in range(len(pairs)):
            if pairs[i]["isPos"] == 1:
                tp += 1
            else:
                fp += 1

            if i == len(pairs) - 1 or pairs[i]["score"] != pairs[i + 1]["score"]:
                fpr = fp / total_neg
                tpr = tp / total_pos
                precision = tp / (tp + fp)
                recall = tpr

                roc_pts.append({"fpr": fpr, "tpr": tpr})
                pr_pts.append({"recall": recall, "precision": precision})
                ap += (recall - prev_recall) * precision
                prev_recall = recall

        auc = 0.0
        for i in range(1, len(roc_pts)):
            dx = roc_pts[i]["fpr"] - roc_pts[i - 1]["fpr"]
            avg_y = (roc_pts[i]["tpr"] + roc_pts[i - 1]["tpr"]) * 0.5
            auc += dx * avg_y

        roc_curves.append(
            {
                "label": labels[c],
                "auc": auc,
                "color": color,
                "points": _downsample(roc_pts),
            }
        )
        pr_curves.append(
            {
                "label": labels[c],
                "averagePrecision": ap,
                "color": color,
                "points": _downsample(pr_pts),
            }
        )

    return roc_curves, pr_curves


def _expand_proba(model, proba, num_classes):
    proba = np.asarray(proba, dtype=float)
    full = np.zeros((proba.shape[0], num_classes), dtype=float)
    for col, cls in enumerate(model.classes_):
        full[:, int(cls)] = proba[:, col]
    return full


def _train_artifact(dataset_id: str, mode: str):
    analysis = get_analysis(dataset_id)
    five_tier = mode == "model7_5tier"

    features9 = analysis["features9"]
    features12 = analysis["features12"]
    specs = features9 if five_tier else features12
    bounds = analysis["bounds9"] if five_tier else analysis["bounds12"]
    cut_bounds = analysis["cutBounds5"] if five_tier else analysis["cutBounds3"]

    classes = list(TIER5_LABELS) if five_tier else list(TIER3_LABELS)
    desc_map = TIER5_DESCRIPTIONS if five_tier else TIER3_DESCRIPTIONS
    color_map = TIER5_COLORS if five_tier else TIER3_COLORS
    tier_key = "fatigueTier5" if five_tier else "fatigueTier3"
    index_key = "fatigueIndex5" if five_tier else "fatigueIndex3"

    records = analysis["records"]
    class_to_idx = {c: i for i, c in enumerate(classes)}

    X = np.array(
        [[float(r["features"][s["key"]]) for s in specs] for r in records], dtype=float
    )
    y = np.array([class_to_idx[r[tier_key]] for r in records], dtype=int)
    indices = np.arange(len(records))

    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, indices, test_size=0.2, random_state=42, shuffle=True
    )

    scaler = StandardScaler().fit(X_train)
    X_train_std = scaler.transform(X_train)
    X_test_std = scaler.transform(X_test)

    # 1. Random Forest
    t0 = time.perf_counter()
    rf = RandomForestClassifier(
        n_estimators=50 if five_tier else 40,
        max_depth=8 if five_tier else 7,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    t1 = time.perf_counter()
    rf_proba = _expand_proba(rf, rf.predict_proba(X_test), len(classes))
    rf_pred = np.argmax(rf_proba, axis=1)
    rf_eval = _evaluate_predictions(y_test, rf_pred, classes)
    rf_time = max(1, round((t1 - t0) * 1000))

    # 2. Multinomial Logistic Regression
    t0 = time.perf_counter()
    lr = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    lr.fit(X_train_std, y_train)
    t1 = time.perf_counter()
    lr_pred = lr.predict(X_test_std)
    lr_eval = _evaluate_predictions(y_test, lr_pred, classes)
    lr_time = max(1, round((t1 - t0) * 1000))

    # 3. RBF SVM
    t0 = time.perf_counter()
    svm = SVC(kernel="rbf", gamma="scale", cache_size=500, random_state=42)
    svm.fit(X_train_std, y_train)
    t1 = time.perf_counter()
    svm_pred = svm.predict(X_test_std)
    svm_eval = _evaluate_predictions(y_test, svm_pred, classes)
    svm_time = max(1, round((t1 - t0) * 1000))

    # 4. Decision Tree
    t0 = time.perf_counter()
    dt = DecisionTreeClassifier(max_depth=5, min_samples_leaf=4, random_state=42)
    dt.fit(X_train, y_train)
    t1 = time.perf_counter()
    dt_pred = dt.predict(X_test)
    dt_eval = _evaluate_predictions(y_test, dt_pred, classes)
    dt_time = max(1, round((t1 - t0) * 1000))

    benchmarks = [
        {
            "modelName": "Random Forest",
            "algorithmKey": "random_forest",
            "accuracy": rf_eval["accuracy"],
            "macroF1": rf_eval["macroF1"],
            "macroPrecision": rf_eval["macroPrecision"],
            "macroRecall": rf_eval["macroRecall"],
            "trainTimeMs": rf_time,
            "confusionMatrix": rf_eval["confusionMatrix"],
            "notes": (
                "50 bootstrap CART trees (max depth 8, sqrt feature sampling)"
                if five_tier
                else "40 bootstrap CART trees (max depth 7, sqrt feature sampling)"
            ),
        },
        {
            "modelName": "Logistic Regression",
            "algorithmKey": "logistic_regression",
            "accuracy": lr_eval["accuracy"],
            "macroF1": lr_eval["macroF1"],
            "macroPrecision": lr_eval["macroPrecision"],
            "macroRecall": lr_eval["macroRecall"],
            "trainTimeMs": lr_time,
            "confusionMatrix": lr_eval["confusionMatrix"],
            "notes": "Multinomial softmax regression on StandardScaled features",
        },
        {
            "modelName": "SVM (RBF Kernel)",
            "algorithmKey": "svm",
            "accuracy": svm_eval["accuracy"],
            "macroF1": svm_eval["macroF1"],
            "macroPrecision": svm_eval["macroPrecision"],
            "macroRecall": svm_eval["macroRecall"],
            "trainTimeMs": svm_time,
            "confusionMatrix": svm_eval["confusionMatrix"],
            "notes": "RBF kernel SVM on StandardScaled features",
        },
        {
            "modelName": "Decision Tree",
            "algorithmKey": "decision_tree",
            "accuracy": dt_eval["accuracy"],
            "macroF1": dt_eval["macroF1"],
            "macroPrecision": dt_eval["macroPrecision"],
            "macroRecall": dt_eval["macroRecall"],
            "trainTimeMs": dt_time,
            "confusionMatrix": dt_eval["confusionMatrix"],
            "notes": "Single CART tree (max depth 5, Gini impurity)",
        },
    ]

    feature_importances = sorted(
        [
            {
                "key": s["key"],
                "label": s["label"],
                "importance": float(rf.feature_importances_[idx]),
            }
            for idx, s in enumerate(specs)
        ],
        key=lambda x: x["importance"],
        reverse=True,
    )

    roc_curves, pr_curves = _compute_roc_and_pr(y_test, rf_proba, classes, color_map)

    error_samples = []
    for k in range(min(120, len(idx_test))):
        rec = records[int(idx_test[k])]
        actual = classes[int(y_test[k])]
        pred_idx = int(rf_pred[k])
        predicted = classes[pred_idx]
        error_samples.append(
            {
                "recordId": rec["id"],
                "subjectName": rec["name"],
                "actual": actual,
                "predicted": predicted,
                "actualDescription": desc_map.get(actual, actual),
                "predictedDescription": desc_map.get(predicted, predicted),
                "confidence": float(rf_proba[k][pred_idx]),
                "isMatch": actual == predicted,
                "fatigueIndex": float(rec[index_key]),
                "dailyUsage": (
                    rec["features"]["daily_usage_hours"]
                    if dataset_id == "data2"
                    else rec["features"]["device_hours_per_day"]
                ),
                "sleepHours": rec["features"]["sleep_hours"],
                "anxiety": (
                    rec["features"]["anxiety_level"]
                    if dataset_id == "data2"
                    else rec["features"]["anxiety_score"]
                ),
            }
        )

    bundle = {
        "datasetId": dataset_id,
        "mode": mode,
        "trainCount": int(len(X_train)),
        "testCount": int(len(X_test)),
        "classes": classes,
        "primaryAccuracy": rf_eval["accuracy"],
        "primaryMacroF1": rf_eval["macroF1"],
        "benchmarks": benchmarks,
        "featureImportances": feature_importances,
        "confusionMatrix": rf_eval["confusionMatrix"],
        "rocCurves": roc_curves,
        "prCurves": pr_curves,
        "errorSamples": error_samples,
    }

    artifact = {
        "analysis": analysis,
        "specs": specs,
        "bounds": bounds,
        "cutBounds": cut_bounds,
        "classes": classes,
        "descMap": desc_map,
        "colorMap": color_map,
        "rf": rf,
        "bundle": bundle,
    }
    return bundle, artifact


def get_pipeline_bundle(dataset_id: str, mode: str):
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown pipeline mode: {mode}")
    key = (dataset_id, mode)
    if key not in _bundle_cache:
        bundle, artifact = _train_artifact(dataset_id, mode)
        _bundle_cache[key] = bundle
        _artifact_cache[key] = artifact
    return _bundle_cache[key]


def get_workspace(dataset_id: str):
    analysis = get_analysis(dataset_id)
    pipeline5 = get_pipeline_bundle(dataset_id, "model7_5tier")
    pipeline3 = get_pipeline_bundle(dataset_id, "model6_3tier")
    return {"analysis": analysis, "pipeline5": pipeline5, "pipeline3": pipeline3}


def predict_single(dataset_id: str, mode: str, values: dict):
    get_pipeline_bundle(dataset_id, mode)
    artifact = _artifact_cache[(dataset_id, mode)]
    specs = artifact["specs"]
    bounds = artifact["bounds"]
    cut = artifact["cutBounds"]
    classes = artifact["classes"]
    desc_map = artifact["descMap"]
    color_map = artifact["colorMap"]
    rf = artifact["rf"]

    input_values = {s["key"]: float(values.get(s["key"], s["defaultValue"])) for s in specs}
    x_vec = [input_values[s["key"]] for s in specs]

    proba = _expand_proba(rf, rf.predict_proba([x_vec]), len(classes))[0]
    pred_idx = int(np.argmax(proba))
    predicted_tier = classes[pred_idx]

    fatigue_index = compute_fatigue_index(input_values, specs, bounds)
    span = max(1e-6, cut["max"] - cut["min"])
    normalized_risk = min(100.0, max(0.0, ((fatigue_index - cut["min"]) / span) * 100.0))

    contributions = []
    for spec in specs:
        raw_value = input_values[spec["key"]]
        scaled = min(1.2, max(-0.2, min_max_scale(raw_value, bounds[spec["key"]])))
        contributions.append(
            {
                "key": spec["key"],
                "label": spec["label"],
                "rawValue": raw_value,
                "unit": spec["unit"],
                "scaledContribution": scaled if spec["direction"] == "strain" else -scaled,
                "direction": spec["direction"],
            }
        )
    contributions.sort(key=lambda c: abs(c["scaledContribution"]), reverse=True)

    return {
        "predictedTier": predicted_tier,
        "description": desc_map.get(predicted_tier, predicted_tier),
        "fatigueIndex": float(fatigue_index),
        "normalizedRiskPct": float(normalized_risk),
        "probabilities": [
            {
                "tier": cls,
                "probability": float(proba[i]),
                "color": color_map.get(cls, "#2563EB"),
            }
            for i, cls in enumerate(classes)
        ],
        "contributions": contributions,
    }
