"""Count repetitions from prominent valleys in each set's joint-angle signal."""

import numpy as np
from scipy.signal import find_peaks

from preprocessing import FPS
from signals import SIGNAL, extract_signal

PROMINENCE_GRID = [0.15, 0.25, 0.35, 0.45, 0.55]
MIN_GAP_GRID = [0.5, 0.8, 1.1, 1.5]


def angle_signal(keypoints_mmfit, exercise, smooth_frames=9):
    sample = {"keypoints": keypoints_mmfit, "exercise": exercise, "set_id": exercise}
    return extract_signal(sample, smooth_frames=smooth_frames)["smooth"]


def find_valleys(signal, prominence_frac, min_gap_frames):
    """Measure prominence relative to the central 90% of this set's angles."""
    signal = np.asarray(signal)
    if len(signal) < 3:
        return np.empty(0, dtype=int)
    span = np.percentile(signal, 95) - np.percentile(signal, 5)
    valleys, _ = find_peaks(-signal, prominence=max(prominence_frac * span, 1e-3),
                            distance=max(int(min_gap_frames), 1))
    return valleys


def count_reps(signal, prominence_frac, min_gap_s, fps=FPS):
    return len(find_valleys(signal, prominence_frac, min_gap_s * fps))


def rep_boundaries(signal, prominence_frac, min_gap_frames):
    """One set-relative (start, stop) slice per valley; stop is exclusive.

    Adjacent reps share the turnaround frame at the maximum between valleys.
    For the outer edges search up to one typical cycle away from the valley.
    """
    valleys = find_valleys(signal, prominence_frac, min_gap_frames)
    if not len(valleys):
        return []
    period = (int(np.median(np.diff(valleys))) if len(valleys) > 1
              else max(2 * int(min_gap_frames), 1))
    first = max(0, valleys[0] - period)
    last = min(len(signal) - 1, valleys[-1] + period)
    anchors = np.r_[first, valleys, last]
    tops = [int(a + np.argmax(signal[a:b + 1])) for a, b in zip(anchors, anchors[1:])]
    return [(a, b + 1) for a, b in zip(tops, tops[1:])]


def counting_signal(sample):
    """Use a minimum at the moving end of a rep (lockout for shoulder presses)."""
    return orient_signal(extract_signal(sample)["smooth"], sample["exercise"])


def orient_signal(angle, exercise):
    """Count the overhead extension for presses and the deepest bend for other exercises."""
    return -angle if exercise == "dumbbell_shoulder_press" else angle


def fit(train_samples):
    """Pick (prominence, min_gap) per exercise with the lowest MAE on training sets."""
    params = {}
    for ex in SIGNAL:
        sets = [(counting_signal(s), s["reps"]) for s in train_samples if s["exercise"] == ex]
        if not sets:
            params[ex] = (0.35, 0.8)
            continue
        best = min(((np.mean([abs(count_reps(sig, p, g) - r) for sig, r in sets]), p, g)
                    for p in PROMINENCE_GRID for g in MIN_GAP_GRID))
        params[ex] = best[1:]
    return params


def predict_set(sample, params):
    """Return count and estimated frame boundaries for one set."""
    prominence, gap_s = params[sample["exercise"]]
    bounds = rep_boundaries(counting_signal(sample), prominence, gap_s * sample.get("fps", FPS))
    return len(bounds), bounds


def predict(samples, params):
    return {s["set_id"]: predict_set(s, params)[0] for s in samples}
