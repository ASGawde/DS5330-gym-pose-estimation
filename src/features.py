"""Turn shared-joint pose sequences into fixed-size model inputs.

Per frame we use:
  * 12 joints x 3 coords, centred on the mid-hip, scaled by torso length and rotated
    into a body-centred frame (36 values)
  * 8 joint angles (elbows, shoulders, hips, knees), divided by 180 (8 values)
for 44 features per frame. Sets are then cut into overlapping windows.
"""
import numpy as np

from preprocessing import FPS, calculate_angle
from joints import SHARED

# name: (a, b, c) -> angle at joint b
ANGLES = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_shoulder": ("left_elbow", "left_shoulder", "left_hip"),
    "right_shoulder": ("right_elbow", "right_shoulder", "right_hip"),
    "left_hip": ("left_shoulder", "left_hip", "left_knee"),
    "right_hip": ("right_shoulder", "right_hip", "right_knee"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle"),
}
ANGLE_NAMES = list(ANGLES)

WINDOW_SECONDS = 2.0
STEP_SECONDS = 1.0


def normalize_shared(kp):
    """Centre at mid-hip and divide by median torso length (mid-hip to mid-shoulder).

    Same idea as preprocessing.normalize_pose, but that one needs the pelvis and
    thorax joints, which BlazePose doesn't have. This version uses only shared
    joints, so it works the same on MM-Fit and on live BlazePose input.
    """
    kp = np.asarray(kp, dtype=np.float32)
    mid_hip = (kp[:, SHARED["left_hip"]] + kp[:, SHARED["right_hip"]]) / 2
    mid_sh = (kp[:, SHARED["left_shoulder"]] + kp[:, SHARED["right_shoulder"]]) / 2
    centred = kp - mid_hip[:, None, :]
    scale = np.median(np.linalg.norm(mid_sh - mid_hip, axis=-1))
    return centred / max(float(scale), 1e-8)


def canonicalize(kp):
    """Rotate a normalized sequence into a body-centred frame.

    +y points from mid-hip to mid-shoulder (up the torso), +x from left hip to
    right hip, +z is the third axis. Uses the average over the sequence, so the
    whole set gets one rotation. This removes differences in camera angle and in
    the axis conventions of MM-Fit and BlazePose, which is a big part of why the
    model struggled on new people.
    """
    kp = np.asarray(kp, dtype=np.float32)
    mid_hip = (kp[:, SHARED["left_hip"]] + kp[:, SHARED["right_hip"]]) / 2
    mid_sh = (kp[:, SHARED["left_shoulder"]] + kp[:, SHARED["right_shoulder"]]) / 2
    up = np.mean(mid_sh - mid_hip, axis=0)
    side = np.mean(kp[:, SHARED["right_hip"]] - kp[:, SHARED["left_hip"]], axis=0)
    y = up / max(np.linalg.norm(up), 1e-8)
    x = side - np.dot(side, y) * y
    if np.linalg.norm(x) < 1e-6:            # degenerate: hips on the torso axis
        x = np.cross(y, [0, 0, 1.0]) if abs(y[2]) < 0.9 else np.cross(y, [1.0, 0, 0])
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    R = np.stack([x, y, z]).astype(np.float32)   # rows are the new axes
    return kp @ R.T


def resample(seq, factor):
    """Change playback speed: factor 1.25 makes the movement 25% faster (fewer frames)."""
    seq = np.asarray(seq, dtype=np.float32)
    T = len(seq)
    new_T = max(int(round(T / factor)), 2)
    src = np.linspace(0, T - 1, new_T)
    flat = seq.reshape(T, -1)
    out = np.stack([np.interp(src, np.arange(T), flat[:, i]) for i in range(flat.shape[1])], axis=1)
    return out.reshape((new_T,) + seq.shape[1:]).astype(np.float32)


def joint_angles(kp):
    """(T, 12, 3) -> (T, 8) angles in degrees, columns in ANGLE_NAMES order."""
    out = np.empty((len(kp), len(ANGLES)), dtype=np.float32)
    for i, (a, b, c) in enumerate(ANGLES.values()):
        out[:, i] = calculate_angle(kp[:, SHARED[a]], kp[:, SHARED[b]], kp[:, SHARED[c]])
    return out


def frame_features(kp_shared, canonical=True):
    """(T, 12, 3) raw shared joints -> (T, 44) features."""
    norm = normalize_shared(kp_shared)
    if canonical:
        norm = canonicalize(norm)
    angles = joint_angles(norm) / 180.0  # angles don't depend on scale; /180 keeps them in [0, 1]
    feats = np.concatenate([norm.reshape(len(norm), -1), angles], axis=1)
    return np.nan_to_num(feats, nan=0.0).astype(np.float32)


def feature_names():
    coords = [f"{j}_{ax}" for j in SHARED for ax in "xyz"]
    return coords + [f"angle_{a}" for a in ANGLE_NAMES]


def make_windows(features, reps, fps=FPS, window_s=WINDOW_SECONDS, step_s=STEP_SECONDS):
    """Cut one set into overlapping windows.

    Returns (windows, rep_targets, starts):
      windows      (N, W, F)
      rep_targets  (N,) approximate reps per window = reps * W / set_length.
                   MM-Fit only labels reps per set, so this assumes a steady pace
                   through the set. It's a regression target, not an exact count.
      starts       (N,) start frame of each window, relative to the set start
    A set shorter than one window gives zero windows.
    """
    w = int(round(window_s * fps))
    step = int(round(step_s * fps))
    T = len(features)
    starts = np.arange(0, T - w + 1, step) if T >= w else np.empty(0, dtype=int)
    windows = np.stack([features[s:s + w] for s in starts]) if len(starts) else \
        np.empty((0, w, features.shape[1]), dtype=np.float32)
    rep_targets = np.full(len(starts), reps * w / T if T else 0.0, dtype=np.float32)
    return windows, rep_targets, starts
