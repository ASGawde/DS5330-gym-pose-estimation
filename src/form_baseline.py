"""Assess individual squat attempts using CFRep's valid and invalid labels."""
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from features import ANGLE_NAMES, joint_angles
from joints import SHARED

# Each threshold is a limit on one measurement. A rep must pass every limit.
RULES = {
    "range": ("knee_range",),
    "bend_finish": ("min_knee", "finish_hip"),
    "range_depth_finish": ("knee_range", "hip_height", "finish_hip"),
}
LIMITS = {
    "knee_range": range(50, 121, 5),
    "min_knee": range(45, 111, 5),
    "finish_hip": range(120, 176, 5),
    "hip_height": np.arange(-2, 14) / 20,
}


def measure_reps(joints, bounds, fps=30):
    """Measure depth and extension from 12 shared world joints for each [start, stop) slice."""
    angles = pd.DataFrame(joint_angles(joints), columns=ANGLE_NAMES)
    hips = joints[:, [SHARED["left_hip"], SHARED["right_hip"]]]
    knees = joints[:, [SHARED["left_knee"], SHARED["right_knee"]]]
    scale = np.nanmedian(np.linalg.norm(hips - knees, axis=2))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Cannot estimate thigh length")
    traces = pd.DataFrame({
        "knee": angles[["left_knee", "right_knee"]].mean(axis=1),
        "hip": angles[["left_hip", "right_hip"]].mean(axis=1),
        "height": (knees[:, :, 1] - hips[:, :, 1]).mean(axis=1) / scale,
    })
    window = 2 * round((0.3 * fps - 1) / 2) + 1
    smooth = traces.rolling(window, center=True, min_periods=1).mean()
    rows = []
    for start, stop in bounds:
        if not 0 <= start < stop <= len(joints):
            raise ValueError(f"Invalid rep interval {start} to {stop}")
        rep = smooth.iloc[start:stop]
        if rep.isna().any().any():
            raise ValueError(f"Missing pose measurements near frame {start}")
        bottom = rep.knee.idxmin()
        rows.append(dict(min_knee=rep.knee.min(), max_knee=rep.knee.max(),
                         knee_range=rep.knee.max() - rep.knee.min(),
                         hip_height=rep.height.min(), finish_hip=rep.loc[bottom:, "hip"].max(),
                         missing_frames=int(traces.iloc[start:stop].isna().any(axis=1).sum())))
    return pd.DataFrame(rows)


def measure_clip(record, joints):
    """Pair each judge decision with the movement inside its annotated video interval."""
    name = record["filename"]
    _, view, subject, *_ = name.split("_")
    parts = record["segments"]
    features = measure_reps(joints, [(p["start"], p["end"] + 1) for p in parts])
    labels = {"rep": "Accepted", "no-rep": "Rejected"}
    return features.assign(clip=name, subject=subject, view=view,
                           attempt=np.arange(1, len(parts) + 1),
                           judge=[labels[p["label"]] for p in parts])


def failures(features, limits):
    """Flag each failed measurement so a rejection can be traced to its rule."""
    return pd.DataFrame({
        name: features[name] > limit if name in ("min_knee", "hip_height") else features[name] < limit
        for name, limit in limits.items()
    })


def fit(training, rule):
    """Choose the limits with the best average recall across accepted and rejected squats."""
    names = RULES[rule]
    rejected = training.judge.eq("Rejected").to_numpy()
    if rejected.all() or not rejected.any():
        raise ValueError("Training requires both accepted and rejected attempts")
    # Reuse each column of decisions while trying different combinations.
    masks = {name: {v: failures(training, {name: v})[name].to_numpy() for v in LIMITS[name]}
             for name in names}
    best_score = -1
    for values in product(*(LIMITS[name] for name in names)):
        limits = dict(zip(names, values))
        reject = np.logical_or.reduce([masks[name][v] for name, v in limits.items()])
        score = (reject[rejected].mean() + (~reject[~rejected]).mean()) / 2
        if score > best_score:
            best_score, best = score, limits
    return best


def cross_validate(features):
    """Predict each person's attempts using thresholds learned from everyone else."""
    predictions = features.copy()
    # Keep the ambiguously named second m3 recording in the same fold as m3.
    groups = features.subject.replace({"m32": "m3"})
    predictions["fold"] = groups
    predictions["always_accept"] = "Accepted"
    settings = []
    for group in groups.unique():
        held_out = groups == group
        for rule in RULES:
            limits = fit(features.loc[~held_out], rule)
            flags = failures(features.loc[held_out], limits)
            predictions.loc[held_out, rule] = np.where(flags.any(axis=1), "Rejected", "Accepted")
            settings.append(dict(held_out=group, rule=rule, **limits))
    return predictions, pd.DataFrame(settings)


def form_metrics(truth, predictions):
    """Report both classes and the confusion matrix, with rejected attempts as positive."""
    labels = ["Accepted", "Rejected"]
    rows = []
    for name, values in predictions.items():
        report = classification_report(truth, values, labels=labels, output_dict=True, zero_division=0)
        tn, fp, fn, tp = confusion_matrix(truth, values, labels=labels).ravel()
        for label in labels:
            scores = report[label]
            rows.append(dict(method=name, label=label, precision=scores["precision"],
                             recall=scores["recall"], f1=scores["f1-score"],
                             accuracy=(tn + tp) / len(truth), macro_f1=report["macro avg"]["f1-score"],
                             tn=tn, fp=fp, fn=fn, tp=tp))
    return pd.DataFrame(rows)
