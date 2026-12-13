"""Extract frame-aligned joint-angle signals from one MM-Fit exercise set."""
import numpy as np

from features import ANGLE_NAMES, joint_angles
from joints import mmfit_to_shared

SIGNAL = {
    "squats": ["left_knee", "right_knee"],
    "lunges": ["left_knee", "right_knee"],
    "pushups": ["left_elbow", "right_elbow"],
    "bicep_curls": ["left_elbow", "right_elbow"],
    "dumbbell_shoulder_press": ["left_elbow", "right_elbow"],
}


def extract_signal(sample, *, joint=None, combine="mean", smooth_frames=9):
    """Turn one exercise set into a curve that shows how the joint bends over time.

    For a squat, the default curve averages the left and right knee angles.
    For alternating curls, combine="min" follows whichever elbow is more bent.
    Use joint to choose a different joint from the exercise default.

    The result contains one value in degrees per frame for each of four curves:
    left, right, raw (the two sides combined), and smooth (a moving average
    of raw). smooth_frames sets the width of that average in frames."""
    return shared_angle_signal(mmfit_to_shared(sample["keypoints"]), sample["exercise"],
                               joint=joint, combine=combine, smooth_frames=smooth_frames)


def shared_angle_signal(keypoints, exercise, *, joint=None, combine="mean", smooth_frames=9):
    """Build the same angle curves from the 12 joints shared by MM-Fit and BlazePose."""
    if combine not in ("mean", "min"):
        raise ValueError("combine must be 'mean' or 'min'")
    if not isinstance(smooth_frames, (int, np.integer)) or smooth_frames < 1 or smooth_frames % 2 == 0:
        raise ValueError("smooth_frames must be a positive odd integer")

    names = SIGNAL[exercise] if joint is None else [f"left_{joint}", f"right_{joint}"]
    angles = joint_angles(keypoints)
    left, right = angles[:, [ANGLE_NAMES.index(name) for name in names]].T
    both = np.isfinite(left) & np.isfinite(right)
    combined = np.fmin(left, right)
    if combine == "mean":
        combined[both] = (left[both] + right[both]) / 2

    valid = np.flatnonzero(np.isfinite(combined))
    if not valid.size:
        raise ValueError(f"No usable joint angles for {exercise}")
    # Fill missing combined angles for filtering. Raw traces retain the gaps.
    filled = np.interp(np.arange(len(combined)), valid, combined[valid])
    padded = np.pad(filled, smooth_frames // 2, mode="edge")
    smooth = np.convolve(padded, np.ones(smooth_frames) / smooth_frames, mode="valid")
    return {"left": left, "right": right, "raw": combined, "smooth": smooth}
