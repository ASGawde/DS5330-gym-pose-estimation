"""Plot MM-Fit poses, joint angles, and baseline counting errors."""

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

from joints import SHARED_CONNECTIONS, mmfit_to_shared
from signals import SIGNAL, extract_signal


def plot_signal(sample, *, thresholds=None, events=(), boundaries=(), combine="mean"):
    """Plot how the joint angle changes during one set, before and after smoothing.

    To see why a rep was counted, pass the low and high thresholds in degrees,
    the detected event frames to mark with dots, or the rep boundaries to
    shade. Frame indices start at zero within the set. Each (start, stop)
    boundary includes start and ends just before stop. Return the figure."""
    signal = extract_signal(sample, combine=combine)
    seconds = (sample["frames"] - sample["frames"][0]) / sample["fps"]
    joint = SIGNAL[sample["exercise"]][0].split("_")[-1]
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    ax.plot(seconds, signal["raw"], color="silver", label="Raw angle")
    ax.plot(seconds, signal["smooth"], color="#193f53", label="Smoothed angle")
    if thresholds is not None:
        for angle, zone in zip(thresholds, ("Bent", "Extended")):
            ax.axhline(angle, ls="--", label=f"{zone} · {angle:g}°")
    for i, (start, stop) in enumerate(boundaries):
        ax.axvspan(seconds[start], seconds[stop - 1], color="#168978",
                   alpha=0.13 if i % 2 == 0 else 0.04,
                   label="Estimated rep intervals" if i == 0 else None)
    if len(events):
        idx = np.asarray(events, dtype=int)
        ax.scatter(seconds[idx], signal["smooth"][idx], color="#bf5b22", zorder=3,
                   label="Detected events")
    ax.set(xlabel="Seconds into set", ylabel=f"{joint.capitalize()} angle (degrees)",
           title=f"{sample['exercise'].replace('_', ' ').capitalize()} · {sample['set_id']} · {sample['reps']} labeled reps")
    ax.legend()
    return fig


def plot_skeleton(sample, frame=0):
    """Draw the person's 3D pose at one moment in the set and return the figure.

    Use frame=0 for the first pose. The axes use the same scale across the
    set so you can compare two frames without the view zooming in or out."""
    poses = mmfit_to_shared(sample["keypoints"])
    fig = plt.figure(figsize=(5, 5), layout="constrained")
    ax = fig.add_subplot(projection="3d")
    ax.set_box_aspect((1, 1, 1))
    lo, hi = poses.min(axis=(0, 1)), poses.max(axis=(0, 1))
    radius = max((hi - lo).max() / 2, 1e-6)
    for center, setter in zip((lo + hi) / 2, (ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        setter(center - radius, center + radius)
    for a, b in SHARED_CONNECTIONS:
        ax.plot(*poses[frame, [a, b]].T, "o-", color="#193f53", markersize=3)
    ax.set(xlabel="X", ylabel="Y", zlabel="Z",
           title=f"{sample['set_id']} · frame {sample['frames'][frame]}")
    return fig


def animate_skeleton(sample, stride=1):
    """Return an animation of the person's 3D skeleton moving through the set.

    Use stride=1 to show every frame or stride=2 to show every other frame.
    The playback time stays the same."""
    if stride < 1:
        raise ValueError("stride must be positive")
    fig = plot_skeleton(sample)
    ax = fig.axes[0]
    poses = mmfit_to_shared(sample["keypoints"])

    def update(frame):
        """Move the skeleton to this frame and show its recording frame number."""
        for line, (a, b) in zip(ax.lines, SHARED_CONNECTIONS):
            line.set_data_3d(*poses[frame, [a, b]].T)
        ax.set_title(f"{sample['set_id']} · frame {sample['frames'][frame]}")

    return FuncAnimation(fig, update, frames=range(0, len(poses), stride),
                         interval=1000 * stride / sample["fps"])


def plot_baseline_metrics(metrics):
    """Show how far each baseline's count is from the label on average.

    Pass the table from baseline_metrics.csv. The returned bar chart groups
    the methods by test split. A bar at 1 means the method missed by one rep
    per set on average."""
    table = metrics.pivot(index="split", columns="method", values="mae")
    table = table.loc[:, ["threshold", "peak", "always_10"]]
    table = table.rename(columns={"threshold": "Threshold", "peak": "Peak",
                                  "always_10": "Always predict 10"})
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    table.plot.bar(ax=ax, rot=0, color=["#ad6525", "#14765e", "#758199"])
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.margins(y=0.18)
    ax.set(xlabel="", ylabel="Mean absolute error (reps per set)",
           title="Counting error on held-out sets")
    ax.legend(title=None)
    return fig
