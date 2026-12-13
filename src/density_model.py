"""Set-level rep counter: predicts a per-frame "rep density" and sums it.

The network is fully convolutional, so it runs on a whole set of any length.
It outputs a non-negative value for every frame, and the sum over the set is
the predicted rep count. It is trained only against the true count per set,
so it never needs the "steady pace" assumption the window model used, and the
running sum gives a live rep counter for free.
"""
import numpy as np
import torch
from torch import nn

from preprocessing import TARGET_EXERCISES
from joints import mmfit_to_shared
from features import normalize_shared, canonicalize, joint_angles, resample

N_COORDS = 36
N_ANGLES = 8
N_FEATURES = N_COORDS + 2 * N_ANGLES + len(TARGET_EXERCISES)   # coords, angles, angle velocity, exercise one-hot


def set_features(kp_canonical, exercise):
    """(T, 12, 3) normalized + canonical joints -> (T, 57) float32 features."""
    T = len(kp_canonical)
    ang = np.nan_to_num(joint_angles(kp_canonical) / 180.0)
    vel = np.vstack([np.zeros((1, N_ANGLES), np.float32), np.diff(ang, axis=0)]) * 10.0
    onehot = np.zeros((T, len(TARGET_EXERCISES)), np.float32)
    onehot[:, TARGET_EXERCISES.index(exercise)] = 1
    return np.nan_to_num(np.concatenate([kp_canonical.reshape(T, -1), ang, vel, onehot], 1)).astype(np.float32)


def prepare_set(sample):
    """MM-Fit sample dict -> canonical shared joints (T, 12, 3)."""
    return canonicalize(normalize_shared(mmfit_to_shared(sample["keypoints"])))


def augment(kp, rng):
    """Random speed change, turn about the vertical axis, body proportions and jitter.

    None of these change how many reps are in the set.
    """
    kp = resample(kp, rng.uniform(0.7, 1.4))
    th = np.radians(rng.uniform(-30, 30))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    kp = kp @ R.T
    kp = kp * rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    return kp + rng.normal(0, 0.02, kp.shape).astype(np.float32)


class MaskedGroupNorm(nn.GroupNorm):
    """Normalize each group over real frames only, keeping existing checkpoint keys."""

    def forward(self, x, mask):
        batch, channels, length = x.shape
        groups = x.reshape(batch, self.num_groups, -1, length)
        if x.dtype in (torch.float16, torch.bfloat16):
            groups = groups.float()
        valid = mask.unsqueeze(1).to(groups.dtype)
        count = (valid.sum(-1, keepdim=True) * groups.size(2)).clamp_min(1)
        mean = (groups * valid).sum((2, 3), keepdim=True) / count
        centered = (groups - mean) * valid
        variance = centered.square().sum((2, 3), keepdim=True) / count
        normalized = (centered * torch.rsqrt(variance + self.eps)).reshape_as(x)
        if self.affine:
            normalized = normalized * self.weight[:, None] + self.bias[:, None]
        return normalized.to(x.dtype) * mask


class ResBlock(nn.Module):
    def __init__(self, ch, dilation, dropout):
        super().__init__()
        self.conv = nn.Conv1d(ch, ch, 5, padding=2 * dilation, dilation=dilation)
        self.norm = MaskedGroupNorm(8, ch)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        return (x + self.drop(torch.relu(self.norm(self.conv(x), mask)))) * mask


class RepDensityNet(nn.Module):
    """Dilations 1..16 with kernel 5 give a ~4 s receptive field, longer than one rep."""

    def __init__(self, n_features=N_FEATURES, hidden=64, dropout=0.3):
        super().__init__()
        self.inp = nn.Conv1d(n_features, hidden, 1)
        self.blocks = nn.ModuleList([ResBlock(hidden, d, dropout) for d in (1, 2, 4, 8, 16)])
        self.out = nn.Conv1d(hidden, 1, 1)

    def forward(self, x, mask):
        """x: (B, T, F), mask: (B, T) of 0/1 -> per-frame density (B, T)."""
        m = mask.unsqueeze(1)
        h = self.inp(x.transpose(1, 2)) * m
        for blk in self.blocks:
            h = blk(h, m)
        # softplus keeps density >= 0; the /30 starts it near a plausible 1 rep per second
        return nn.functional.softplus(self.out(h)).squeeze(1) / 30.0 * mask


def pad_batch(feats):
    T = max(len(f) for f in feats)
    x = np.zeros((len(feats), T, feats[0].shape[1]), np.float32)
    m = np.zeros((len(feats), T), np.float32)
    for i, f in enumerate(feats):
        x[i, :len(f)] = f
        m[i, :len(f)] = 1
    return torch.from_numpy(x), torch.from_numpy(m)


def predict_counts(models, feats, batch=16):
    """Average count over an ensemble of models."""
    out = np.zeros(len(feats))
    for model in models:
        model.eval()
        with torch.no_grad():
            for i in range(0, len(feats), batch):
                x, m = pad_batch(feats[i:i + batch])
                out[i:i + batch] += model(x, m).sum(1).numpy()
    return out / len(models)
