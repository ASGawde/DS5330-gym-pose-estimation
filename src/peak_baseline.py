"""Angle-based peak-detection rep counter.

A simple stand-in for Anish's baseline, so the learned model has something to be
compared against now. Swap in his counts later by putting them in the same table.

For each exercise we follow one joint angle (averaged over left and right),
smooth it, and count its valleys (the bent position of each rep). The two
thresholds (how deep a valley must be, and the minimum time between reps)
are picked per exercise on the training split.
"""
import numpy as np
from scipy.signal import find_peaks

from preprocessing import FPS
from joints import mmfit_to_shared
from features import normalize_shared, joint_angles, ANGLE_NAMES

SIGNAL = {
    "squats": ["left_knee", "right_knee"],
    "lunges": ["left_knee", "right_knee"],
    "pushups": ["left_elbow", "right_elbow"],
    "bicep_curls": ["left_elbow", "right_elbow"],
    "dumbbell_shoulder_press": ["left_elbow", "right_elbow"],
}
PROMINENCE_GRID = [0.15, 0.25, 0.35, 0.45, 0.55]   # fraction of the angle's range
MIN_GAP_GRID = [0.5, 0.8, 1.1, 1.5]                # seconds between reps


def angle_signal(keypoints_mmfit, exercise, smooth_frames=9):
    angles = joint_angles(normalize_shared(mmfit_to_shared(keypoints_mmfit)))
    cols = [ANGLE_NAMES.index(n) for n in SIGNAL[exercise]]
    sig = np.nanmean(angles[:, cols], axis=1)
    sig = np.nan_to_num(sig, nan=np.nanmedian(sig))
    kernel = np.ones(smooth_frames) / smooth_frames
    return np.convolve(np.pad(sig, smooth_frames // 2, mode="edge"), kernel, mode="valid")


def count_reps(signal, prominence_frac, min_gap_s, fps=FPS):
    span = np.percentile(signal, 95) - np.percentile(signal, 5)
    valleys, _ = find_peaks(-signal, prominence=max(prominence_frac * span, 1e-3),
                            distance=max(int(min_gap_s * fps), 1))
    return len(valleys)


def fit(train_samples):
    """Pick (prominence, min_gap) per exercise with the lowest MAE on training sets."""
    params = {}
    for ex in SIGNAL:
        sets = [(angle_signal(s["keypoints"], ex), s["reps"]) for s in train_samples if s["exercise"] == ex]
        if not sets:
            params[ex] = (0.35, 0.8)
            continue
        best = min(((np.mean([abs(count_reps(sig, p, g) - r) for sig, r in sets]), p, g)
                    for p in PROMINENCE_GRID for g in MIN_GAP_GRID))
        params[ex] = best[1:]
    return params


def predict(samples, params):
    return {s["set_id"]: count_reps(angle_signal(s["keypoints"], s["exercise"]), *params[s["exercise"]])
            for s in samples}
