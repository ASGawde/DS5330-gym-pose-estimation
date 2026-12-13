"""Track and count one recorded exercise set at its original frame rate."""
from pathlib import Path

import cv2
import numpy as np

from joints import SHARED, blazepose_to_shared
from peak_baseline import find_valleys, orient_signal, rep_boundaries
from signals import SIGNAL, shared_angle_signal


def track_video(path):
    """Keep the 3D joints for measuring angles and the 2D joints for drawing them."""
    import mediapipe as mp

    video = cv2.VideoCapture(str(path))
    fps = video.get(cv2.CAP_PROP_FPS)
    expected = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    world, image = [], []
    try:
        if not video.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"Cannot read the video or its frame rate: {path}")
        with mp.solutions.pose.Pose(model_complexity=1) as tracker:
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                height, width = frame.shape[:2]
                scale = min(1, 640 / max(height, width))
                frame = cv2.resize(frame, (round(width * scale), round(height * scale)))
                result = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                for points, frames in [(result.pose_world_landmarks, world),
                                       (result.pose_landmarks, image)]:
                    coords = np.full((33, 3), np.nan, dtype=np.float32)
                    if points:
                        coords[:] = [(p.x, p.y, p.z) for p in points.landmark]
                    frames.append(coords)
    finally:
        video.release()
    if not world or (expected > 0 and len(world) != expected):
        raise ValueError(f"Decoded {len(world)} of {expected} frames in {path}")
    return fps, blazepose_to_shared(world), blazepose_to_shared(image)[:, :, :2]


def analyze_video(path, exercise, params, *, replay=False):
    """Count attempts using settings from peak_baseline.fit and optionally save a replay.

    Choose the exercise before processing a single set. Each (start, stop) pair
    indexes the original video frames, with stop just after the last frame.
    """
    if exercise not in SIGNAL:
        raise ValueError(f"Choose one of {list(SIGNAL)}")
    prominence, seconds = params[exercise]
    fps, joints, image = track_video(path)
    window = 2 * round((0.3 * fps - 1) / 2) + 1
    signal = shared_angle_signal(joints, exercise, smooth_frames=window)
    tracked = np.isfinite(signal["raw"])
    gaps = np.diff(np.r_[-1, np.flatnonzero(tracked), len(tracked)]) - 1
    if tracked.mean() < 0.95 or gaps.max() > max(1, round(fps / 6)):
        raise ValueError(f"Tracking gaps too large in {path} ({tracked.mean():.1%} coverage)")
    joint = SIGNAL[exercise][0].split("_")[1]
    chain = ("hip", "knee", "ankle") if joint == "knee" else ("shoulder", "elbow", "wrist")
    indices = [[SHARED[f"{side}_{part}"] for part in chain] for side in ("left", "right")]
    signal.update(image_joints=image[:, indices], joint=joint, exercise=exercise)
    curve = orient_signal(signal["smooth"], exercise)
    events = find_valleys(curve, prominence, seconds * fps)
    bounds = rep_boundaries(curve, prominence, seconds * fps)
    result = dict(count=len(events), events=events, boundaries=bounds, fps=fps,
                  signal=signal, joints=joints, coverage=tracked.mean())
    if replay:
        from video_replay import render_replay
        result["replay"] = render_replay(Path(path), fps, signal, events)
    return result
