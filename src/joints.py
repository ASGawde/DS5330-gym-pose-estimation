"""Shared joint set for MM-Fit (17-joint 3D skeleton) and MediaPipe BlazePose (33 landmarks).

The model is trained only on these 12 joints, so it can later take live BlazePose
input without retraining. Both skeletons have all 12; everything else (head,
spine, hands, feet details) is dropped.
"""
import numpy as np

from preprocessing import JOINTS as MMFIT_JOINTS

# Order used everywhere in the model pipeline (index 0..11).
SHARED_JOINTS = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
]
SHARED = {name: i for i, name in enumerate(SHARED_JOINTS)}

# MM-Fit names the ankle joint "foot".
_MMFIT_NAME = {name: name for name in SHARED_JOINTS}
_MMFIT_NAME["left_ankle"] = "left_foot"
_MMFIT_NAME["right_ankle"] = "right_foot"

# MM-Fit's 3D pose uses the Human3.6M joint order, where joint 1 is the person's
# RIGHT hip and joint 11 their LEFT shoulder. preprocessing.JOINTS labels them the
# other way round. Checked on the real data: during squats the knees bend towards
# the side that JOINTS calls "right", i.e. its left/right are mirrored.
# So we swap sides here to match BlazePose, which uses the person's own left/right.
MMFIT_SIDES_SWAPPED = True


def _mmfit_index(name):
    if MMFIT_SIDES_SWAPPED:
        name = name.replace("left_", "TMP_").replace("right_", "left_").replace("TMP_", "right_")
    return MMFIT_JOINTS[_MMFIT_NAME[name]]


MMFIT_TO_SHARED = [_mmfit_index(name) for name in SHARED_JOINTS]

# MediaPipe BlazePose landmark indices (PoseLandmark enum).
BLAZEPOSE_TO_SHARED = [
    11, 12,  # shoulders
    13, 14,  # elbows
    15, 16,  # wrists
    23, 24,  # hips
    25, 26,  # knees
    27, 28,  # ankles
]

# Bones on the shared skeleton, for plotting.
SHARED_CONNECTIONS = [
    (0, 1), (0, 2), (2, 4), (1, 3), (3, 5),
    (0, 6), (1, 7), (6, 7),
    (6, 8), (8, 10), (7, 9), (9, 11),
]


def mmfit_to_shared(keypoints):
    """(T, 17, 3) MM-Fit keypoints -> (T, 12, 3) shared joints."""
    return np.asarray(keypoints)[:, MMFIT_TO_SHARED, :]


def blazepose_to_shared(landmarks):
    """(T, 33, 3) BlazePose landmarks (use pose_world_landmarks x, y, z) -> (T, 12, 3)."""
    return np.asarray(landmarks)[:, BLAZEPOSE_TO_SHARED, :]
