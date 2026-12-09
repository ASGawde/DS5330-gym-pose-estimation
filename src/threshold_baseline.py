"""Count complete exercise cycles using two exercise-specific angle thresholds."""

import numpy as np

from preprocessing import TARGET_EXERCISES
from signals import extract_signal


def rep_boundaries(angles, low, high, *, starts_bent=False):
    """Find the frames where each complete rep starts and ends.

    For a squat, start at the last frame with straight knees (angle >= high),
    follow the bend until the angle reaches low or below, and finish when
    the knees straighten to high again. For an exercise that starts bent,
    set starts_bent=True to follow the same steps in reverse.

    Each pair can be used as angles[start:stop]. For example, (6, 40)
    includes frames 6 through 39 of this set. A partial rep at either end
    of the recording is skipped."""
    if low >= high:
        raise ValueError("low must be below high")
    bent = angles <= low
    extended = angles >= high
    resting, opposite = (bent, extended) if starts_bent else (extended, bent)

    # Only zone changes can begin or complete a cycle. Keep the original
    # indices so neutral frames between the two thresholds stay in each rep.
    indices = np.flatnonzero(resting | opposite)
    zones = resting[indices]
    switches = np.flatnonzero(zones[1:] != zones[:-1]) + 1
    bounds = []
    start = None
    for i in switches:
        if not zones[i]:
            start = int(indices[i - 1])
        elif start is not None:
            bounds.append((start, int(indices[i]) + 1))
            start = None
    return bounds


def fit(train_samples):
    """Choose a bent angle and a straight angle for each exercise.

    Try pairs of angles on labeled training sets and keep the pair with the
    smallest total counting error. Return the chosen (low, high) pair for
    each exercise so it can be used on new sets."""
    params = {}
    for exercise in TARGET_EXERCISES:
        examples = [(extract_signal(s)["smooth"], s["reps"]) for s in train_samples
                    if s["exercise"] == exercise]
        if not examples:
            raise ValueError(f"No training sets for {exercise}")
        starts_bent = exercise == "dumbbell_shoulder_press"
        # Prefer the wider threshold gap when multiple pairs tie on count error.
        candidates = []
        for low in range(30, 151, 10):
            for high in range(low + 20, 181, 10):
                error = sum(abs(len(rep_boundaries(a, low, high, starts_bent=starts_bent)) - n)
                            for a, n in examples)
                candidates.append((error, low - high, low, high))
        _, _, low, high = min(candidates)
        params[exercise] = (low, high)
    return params


def predict_set(sample, params):
    """Count the complete reps in one set using the angles chosen by fit.

    Return the count and a list of (start, stop) frame pairs so you can
    look at the movement the counter identified as each rep."""
    exercise = sample["exercise"]
    bounds = rep_boundaries(extract_signal(sample)["smooth"], *params[exercise],
                            starts_bent=exercise == "dumbbell_shoulder_press")
    return len(bounds), bounds
