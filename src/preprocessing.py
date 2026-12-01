import numpy as np
import pandas as pd
from pathlib import Path

# ---------------- Configuration ----------------

FPS = 30
MIN_COVERAGE = 0.95
MAX_INTERNAL_GAP = 5

TARGET_EXERCISES = [
    "squats",
    "pushups",
    "bicep_curls",
    "dumbbell_shoulder_press",
    "lunges"
]

JOINTS = {
    "pelvis": 0,
    "left_hip": 1,
    "left_knee": 2,
    "left_foot": 3,
    "right_hip": 4,
    "right_knee": 5,
    "right_foot": 6,
    "spine": 7,
    "thorax": 8,
    "neck_nose": 9,
    "head": 10,
    "right_shoulder": 11,
    "right_elbow": 12,
    "right_wrist": 13,
    "left_shoulder": 14,
    "left_elbow": 15,
    "left_wrist": 16
}

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3),
    (0, 4), (4, 5), (5, 6),
    (0, 7), (7, 8), (8, 9), (9, 10),
    (8, 11), (11, 12), (12, 13),
    (8, 14), (14, 15), (15, 16)
]


# ---------------- Data loading ----------------

def get_sessions(data_path):
    """Return sessions containing poses and labels."""
    data_path = Path(data_path)

    return sorted([
        p.name for p in data_path.iterdir()
        if p.is_dir()
        and (p / f"{p.name}_pose_3d.npy").exists()
        and (p / f"{p.name}_labels.csv").exists()
    ])


def load_session(data_path, session):
    """Load 3D keypoints and annotations."""
    path = Path(data_path) / session

    pose = np.load(path / f"{session}_pose_3d.npy")

    frames = pose[0, :, 0].astype(int)

    keypoints = pose[:, :, 1:].transpose(1, 2, 0)
    keypoints = keypoints.astype(np.float32)

    labels = pd.read_csv(
        path / f"{session}_labels.csv",
        header=None,
        names=["start_frame", "end_frame", "reps", "exercise"]
    )

    labels["exercise"] = labels["exercise"].str.strip()

    return keypoints, frames, labels


# ---------------- Set extraction ----------------

def extract_set(keypoints, frames, annotation):
    """Extract keypoints within annotation boundaries."""
    start = annotation["start_frame"]
    end = annotation["end_frame"]

    mask = (frames >= start) & (frames <= end)

    return keypoints[mask], frames[mask]


# ---------------- Missing frames ----------------

def interpolate_frames(keypoints, frames):
    """Interpolate short internal gaps without extrapolation."""
    if len(frames) < 2:
        return keypoints, frames

    gaps = np.diff(frames) - 1

    if gaps.max() > MAX_INTERNAL_GAP:
        raise ValueError("Internal frame gap exceeds limit")

    full_frames = np.arange(frames[0], frames[-1] + 1)

    if len(full_frames) == len(frames):
        return keypoints, frames

    interpolated = np.empty(
        (len(full_frames), 17, 3),
        dtype=np.float32
    )

    for joint in range(17):
        for coord in range(3):
            interpolated[:, joint, coord] = np.interp(
                full_frames,
                frames,
                keypoints[:, joint, coord]
            )

    return interpolated, full_frames


# ---------------- Pose utilities ----------------

def calculate_angle(a, b, c):
    """Calculate angle ABC in degrees."""
    ba = a - b
    bc = c - b

    dot = np.sum(ba * bc, axis=-1)

    norm = (
        np.linalg.norm(ba, axis=-1)
        * np.linalg.norm(bc, axis=-1)
    )

    cosine = np.divide(
        dot, norm,
        out=np.full_like(dot, np.nan),
        where=norm > 1e-8
    )

    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def normalize_pose(keypoints):
    """Center at pelvis and normalize body scale."""
    centered = keypoints - keypoints[:, 0:1, :]

    torso_lengths = np.linalg.norm(
        keypoints[:, JOINTS["thorax"]]
        - keypoints[:, JOINTS["pelvis"]],
        axis=-1
    )

    scale = np.median(torso_lengths)

    return centered / max(scale, 1e-8)


# ---------------- Dataset preparation ----------------

def load_dataset(data_path, exercises=None, sessions=None):
    """Return preprocessed exercise sequences."""

    if exercises is None:
        exercises = TARGET_EXERCISES

    if sessions is None:
        sessions = get_sessions(data_path)

    dataset = []

    for session in sessions:

        keypoints, frames, labels = load_session(
            data_path, session
        )

        labels = labels[
            labels["exercise"].isin(exercises)
        ]

        for idx, row in labels.iterrows():

            kp, fr = extract_set(keypoints, frames, row)

            expected = row["end_frame"] - row["start_frame"] + 1
            coverage = len(fr) / expected

            # Reject insufficient or invalid data
            if coverage < MIN_COVERAGE:
                continue

            if not np.isfinite(kp).all():
                continue

            original_length = len(fr)

            missing_start = fr[0] - row["start_frame"]
            missing_end = row["end_frame"] - fr[-1]

            # Repair small internal gaps
            try:
                kp, fr = interpolate_frames(kp, fr)
            except ValueError:
                continue

            dataset.append({
                "set_id": f"{session}_{idx}",
                "session": session,
                "exercise": row["exercise"],
                "reps": int(row["reps"]),
                "keypoints": kp,
                "frames": fr,
                "fps": FPS,
                "coverage": coverage,
                "missing_start": int(missing_start),
                "missing_end": int(missing_end),
                "interpolated_frames": len(fr) - original_length
            })

    return dataset
