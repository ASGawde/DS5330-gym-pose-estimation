"""Rep splitting and synthetic "partial range" form errors for MM-Fit.

MM-Fit has no form labels, so we make them. Every rep in MM-Fit is treated as
"correct", and a "partial range" copy of a rep is made by replaying the rep's own
real poses, but only through part of its range of motion:

  * squats, lunges: not going down as far (knee bends less)
  * pushups: not going down as far (elbow bends less)
  * bicep curls: not curling all the way up (elbow bends less)
  * shoulder press: not pressing to lockout (elbow straightens less)

How: for each frame we take the rep's main angle (knee or elbow), shrink its
distance from the rep's start position by a factor alpha (0.4 to 0.8, so 20% to
60% of the range is lost), and look up the real frame of the same rep that has
that angle. Every output frame is therefore a real pose of the same person, so
bone lengths and posture stay natural. The labels are still synthetic and this
must be said in the report.
"""
import numpy as np
from scipy.signal import find_peaks

from features import joint_angles, ANGLE_NAMES, resample
from peak_baseline import SIGNAL

# Which end of the movement stays put in a partial rep.
# "top": the extended position is kept and the bent end is cut short.
# "bottom": the bent position is kept and the extended end (lockout) is cut short.
ANCHOR = {
    "squats": "top",
    "lunges": "top",
    "pushups": "top",
    "bicep_curls": "top",
    "dumbbell_shoulder_press": "bottom",
}
ALPHA_RANGE = (0.4, 0.8)   # fraction of the range of motion that a partial rep keeps
LABELS = ["correct", "partial"]


def main_angle(kp, exercise, smooth_frames=9):
    """(T, 12, 3) normalized joints -> (T,) smoothed main angle in degrees (mean of left and right)."""
    ang = joint_angles(kp)
    cols = [ANGLE_NAMES.index(n) for n in SIGNAL[exercise]]
    sig = np.nanmean(ang[:, cols], axis=1)
    sig = np.nan_to_num(sig, nan=np.nanmedian(sig))
    if len(sig) < smooth_frames:
        return sig
    k = np.ones(smooth_frames) / smooth_frames
    return np.convolve(np.pad(sig, smooth_frames // 2, mode="edge"), k, mode="valid")


def split_reps(sig, prominence_frac, min_gap_frames):
    """Cut a set into reps from its main angle.

    The bent position of each rep is a valley of the angle (found like the peak
    detection counter does). Rep boundaries are the highest point between two
    valleys; the first and last rep are cut at the highest point within one
    typical rep length before / after their valley.
    Returns a list of (start, end) frame pairs, end exclusive.
    """
    span = np.percentile(sig, 95) - np.percentile(sig, 5)
    valleys, _ = find_peaks(-sig, prominence=max(prominence_frac * span, 1e-3),
                            distance=max(int(min_gap_frames), 1))
    if len(valleys) == 0:
        return []
    typical = int(np.median(np.diff(valleys))) if len(valleys) > 1 else 2 * int(min_gap_frames)
    bounds = [max(0, valleys[0] - typical) + int(np.argmax(sig[max(0, valleys[0] - typical):valleys[0] + 1]))]
    for a, b in zip(valleys[:-1], valleys[1:]):
        bounds.append(a + int(np.argmax(sig[a:b + 1])))
    last = valleys[-1]
    bounds.append(last + int(np.argmax(sig[last:min(len(sig), last + typical + 1)])))
    reps = [(s, e + 1) for s, e in zip(bounds[:-1], bounds[1:]) if e - s >= 10]
    return reps


def make_partial(kp_rep, sig_rep, exercise, alpha, smooth_frames=5):
    """Return a partial-range version of one rep (alpha=1 returns it unchanged apart from light smoothing).

    kp_rep: (T, 12, 3) joints of one rep, sig_rep: (T,) its main angle.
    """
    T = len(sig_rep)
    v = int(np.argmin(sig_rep))
    top_end, bottom_end = float(np.max(sig_rep)), float(np.min(sig_rep))
    if ANCHOR[exercise] == "top":
        target = top_end - alpha * (top_end - sig_rep)
    else:
        target = bottom_end + alpha * (sig_rep - bottom_end)
    idx = np.empty(T, dtype=int)
    for t in range(T):
        lo, hi = (0, v + 1) if t <= v else (v, T)      # look in the same half of the rep (down or up)
        idx[t] = lo + int(np.argmin(np.abs(sig_rep[lo:hi] - target[t])))
    out = kp_rep[idx]
    if smooth_frames > 1 and T > smooth_frames:          # smooth the small jumps that the lookup makes
        k = np.ones(smooth_frames) / smooth_frames
        flat = out.reshape(T, -1)
        pad = np.pad(flat, ((smooth_frames // 2, smooth_frames // 2), (0, 0)), mode="edge")
        flat = np.stack([np.convolve(pad[:, i], k, mode="valid") for i in range(flat.shape[1])], 1)
        out = flat.reshape(kp_rep.shape)
    return out.astype(np.float32)


def view_noise(kp, view_deg, rng, sigma_image=0.02, sigma_depth=0.10):
    """Simulate a single camera at view_deg around the person (0 = in front, 90 = side).

    A monocular pose model like BlazePose is much less sure about depth than about
    the image plane, so the noise along the camera's line of sight is larger.
    Joints are turned into the camera's frame, noised, and turned back.
    """
    th = np.radians(view_deg)
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    cam = kp @ R.T
    noise = rng.normal(0, 1, cam.shape).astype(np.float32) * np.array([sigma_image, sigma_image, sigma_depth],
                                                                       np.float32)
    # smooth the noise over time a little, so it looks like tracker jitter rather than white noise
    k = np.ones(3) / 3
    noise = np.apply_along_axis(lambda x: np.convolve(np.pad(x, 1, mode="edge"), k, mode="valid"), 0, noise)
    return (cam + noise) @ R


def sample_alpha(rng):
    return float(rng.uniform(*ALPHA_RANGE))


def rep_range(sig_rep):
    return float(np.max(sig_rep) - np.min(sig_rep))
