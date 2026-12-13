r"""Form classification: is each rep full range or partial range?

Run from the repo root:
    & 'C:\Users\arjun\AppData\Local\Python\pythoncore-3.14-64\python.exe' src\train_form.py

Steps:
  1. Load MM-Fit, split by person with splits.py, cut every set into reps.
  2. Make labelled reps: each real rep is "correct", and a copy replayed through only
     40-80% of its range of motion is "partial" (see form_errors.py). Training reps
     get a fresh random copy every epoch; val/test reps get one fixed copy each.
  3. Baseline: one threshold per exercise on the range of motion of the main angle
     (knee or elbow), picked on train.
  4. Learned model: a small 1D CNN on the whole rep (joints, angles, angle speed).
  5. Prints per-class precision / recall / F1 per exercise, plus a speed test and a
     camera viewpoint test on unseen people. Writes results\form_predictions.csv and
     results\form_classifier_seed*.pt.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import precision_recall_fscore_support

from preprocessing import load_dataset, TARGET_EXERCISES, FPS
from splits import split_dataset
from build_dataset import find_data_root
from features import canonicalize, resample
import density_model as dm
import peak_baseline
import form_errors as fe

REP_FRAMES = 48          # every rep is resampled to this many frames
EVAL_SPLITS = ["val", "test", "unseen_test"]


# ---------------- reps ----------------

def cut_reps(splits, params, speed=1.0):
    """Every rep of every set, as dicts with its joints (set-canonical frame) and main angle."""
    out = {}
    for name, samples in splits.items():
        reps = []
        for x in samples:
            kp = dm.prepare_set(x)
            if speed != 1.0:
                kp = resample(kp, speed)
            sig = fe.main_angle(kp, x["exercise"])
            prom, gap = params[x["exercise"]]
            for i, (a, b) in enumerate(fe.split_reps(sig, prom, gap * FPS / speed)):
                reps.append({"set_id": x["set_id"], "rep": i, "exercise": x["exercise"],
                             "kp": kp[a:b], "sig": sig[a:b]})
        out[name] = reps
    return out


N_SUMMARY = 3 * dm.N_ANGLES     # min, max and range of each angle over the rep
N_FEATURES = dm.N_FEATURES + N_SUMMARY


def rep_features(kp, exercise):
    """(T, 12, 3) joints of one rep -> (REP_FRAMES, 81) features.

    Per frame: the 57 features of the rep counter (joints, angles, angle speed,
    exercise). Plus the min, max and range of each angle over the whole rep,
    repeated on every frame, so the network sees the rep's range of motion directly.
    """
    kp = canonicalize(kp)
    f = dm.set_features(resample(kp, len(kp) / REP_FRAMES), exercise)
    ang = f[:, dm.N_COORDS:dm.N_COORDS + dm.N_ANGLES]
    lo, hi = ang.min(0), ang.max(0)
    summary = np.tile(np.concatenate([lo, hi, hi - lo]), (len(f), 1))
    return np.concatenate([f, summary], 1).astype(np.float32)


def labelled_copy(rep, partial, rng, alpha=None):
    alpha = (fe.sample_alpha(rng) if alpha is None else alpha) if partial else 1.0
    return fe.make_partial(rep["kp"], rep["sig"], rep["exercise"], alpha), alpha


def augment(kp, rng):
    """Turn about the vertical axis, stretch body proportions, add tracker jitter.

    Half the time the jitter is the one-camera depth noise of the viewpoint test,
    from a random camera angle, so the model gets used to noisy depth.
    """
    th = np.radians(rng.uniform(-30, 30))
    c, s = np.cos(th), np.sin(th)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], np.float32)
    kp = (kp @ R.T) * rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    if rng.random() < 0.5:
        return fe.view_noise(kp, rng.uniform(0, 90), rng)
    return kp + rng.normal(0, 0.02, kp.shape).astype(np.float32)


def fixed_eval_set(reps, seed, view_deg=None):
    """Each rep twice: once as it is (correct) and once as a partial rep. Same seed -> same set."""
    rng = np.random.default_rng(seed)
    rows, kps = [], []
    for r in reps:
        for partial in (0, 1):
            kp, alpha = labelled_copy(r, partial, rng)
            if view_deg is not None:
                kp = fe.view_noise(kp, view_deg, rng)
            kps.append(kp)
            rows.append({"set_id": r["set_id"], "rep": r["rep"], "exercise": r["exercise"],
                         "label": partial, "alpha": alpha})
    return pd.DataFrame(rows), kps


# ---------------- baseline: range-of-motion threshold ----------------

def rom(kp, exercise):
    return fe.rep_range(fe.main_angle(canonicalize(kp), exercise))


def fit_rom_thresholds(train_reps, seed=0, copies=3):
    rng = np.random.default_rng(seed)
    thr = {}
    for ex in TARGET_EXERCISES:
        vals, ys = [], []
        for r in [r for r in train_reps if r["exercise"] == ex]:
            for _ in range(copies):
                for partial in (0, 1):
                    kp, _ = labelled_copy(r, partial, rng)
                    vals.append(rom(kp, ex))
                    ys.append(partial)
        vals, ys = np.array(vals), np.array(ys)
        cands = np.unique(np.round(vals, 1))
        acc = [np.mean((vals < c) == ys) for c in cands]
        thr[ex] = float(cands[int(np.argmax(acc))])
    return thr


def predict_rom(df, kps, thr):
    return np.array([float(rom(k, e) < thr[e]) for k, e in zip(kps, df["exercise"])])


# ---------------- learned model ----------------

class RepClassifier(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=64, dropout=0.3):
        super().__init__()
        layers, ch = [], n_features
        for d in (1, 2, 4, 8):
            layers += [nn.Conv1d(ch, hidden, 5, padding=2 * d, dilation=d), nn.GroupNorm(8, hidden),
                       nn.ReLU(), nn.Dropout(dropout)]
            ch = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(2 * hidden, 1)

    def forward(self, x):
        """x: (B, REP_FRAMES, F) -> logit that the rep is partial, (B,)"""
        h = self.body(x.transpose(1, 2))
        return self.head(torch.cat([h.mean(2), h.amax(2)], 1)).squeeze(1)


def predict_cnn(models, feats, batch=256):
    x = torch.from_numpy(np.stack(feats))
    out = np.zeros(len(feats))
    for m in models:
        m.eval()
        with torch.no_grad():
            for i in range(0, len(x), batch):
                out[i:i + batch] += torch.sigmoid(m(x[i:i + batch])).numpy()
    return out / len(models)


def train_one(train_reps, val_feats, val_y, seed, epochs, patience, batch=64, lr=2e-3,
              *, alpha_sampler=fe.sample_alpha):
    """Change only the training partials when testing another range sampler."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = RepClassifier()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, best_state, best_epoch, since = np.inf, None, -1, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_reps))
        losses = []
        for i in range(0, len(order), batch):
            feats, ys = [], []
            for j in order[i:i + batch]:
                r = train_reps[j]
                partial = int(rng.random() < 0.5)
                alpha = alpha_sampler(rng) if partial else 1.0
                kp, _ = labelled_copy(r, partial, rng, alpha=alpha)
                feats.append(rep_features(augment(kp, rng), r["exercise"]))
                ys.append(partial)
            loss = nn.functional.binary_cross_entropy_with_logits(
                model(torch.from_numpy(np.stack(feats))), torch.tensor(ys, dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        sched.step()
        p = np.clip(predict_cnn([model], val_feats), 1e-6, 1 - 1e-6)
        val_loss = float(-np.mean(val_y * np.log(p) + (1 - val_y) * np.log(1 - p)))
        if val_loss < best - 1e-4:
            best, best_epoch, since = val_loss, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if epoch % 5 == 0:
            print(f"    epoch {epoch:3d}  train loss {np.mean(losses):.3f}  val loss {val_loss:.3f}  "
                  f"val acc {np.mean((p > 0.5) == val_y):.3f}")
        if since >= patience:
            break
    model.load_state_dict(best_state)
    print(f"    best val loss {best:.3f} at epoch {best_epoch}")
    return model


# ---------------- reporting ----------------

def prf_table(df, methods, by="exercise"):
    """Per-class precision, recall, F1 (class 'correct' and class 'partial') for each method and group."""
    rows = []
    groups = list(df.groupby(by, sort=False)) + [("ALL", df)]
    for g, d in groups:
        for m in methods:
            p, r, f, n = precision_recall_fscore_support(d["label"], d[m], labels=[0, 1], zero_division=0)
            for k, cls in enumerate(fe.LABELS):
                rows.append({by: g, "method": m, "class": cls, "precision": p[k], "recall": r[k], "f1": f[k],
                             "n": int(n[k])})
    return pd.DataFrame(rows).round(3)


def short_table(df, methods, by):
    """Macro F1 (average of the two classes) and accuracy per group."""
    rows = []
    for g, d in df.groupby(by, sort=False):
        row = {by: g}
        for m in methods:
            _, _, f, _ = precision_recall_fscore_support(d["label"], d[m], labels=[0, 1], zero_division=0)
            row[f"{m}_macroF1"] = f.mean()
            row[f"{m}_acc"] = (d["label"] == d[m]).mean()
        rows.append(row)
    return pd.DataFrame(rows).round(3).to_string(index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="MM-Fit folder, or a parent of it (default: data)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3, help="number of models to train and average")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    root = find_data_root(args.data)
    print(f"Loading MM-Fit from {root.resolve()}")
    splits = split_dataset(load_dataset(root))
    params = peak_baseline.fit(splits["train"])      # also used to cut sets into reps
    reps = cut_reps(splits, params)
    print("Reps: " + ", ".join(f"{s} {len(v)}" for s, v in reps.items()))

    evals = {s: fixed_eval_set(reps[s], seed=100 + i) for i, s in enumerate(EVAL_SPLITS)}
    feats = {s: [rep_features(k, e) for k, e in zip(kps, df["exercise"])] for s, (df, kps) in evals.items()}

    print("\nFitting range-of-motion thresholds on train...")
    thr = fit_rom_thresholds(reps["train"])
    print("    " + ", ".join(f"{e} {t:.0f} deg" for e, t in thr.items()))

    models = []
    for seed in range(args.seeds):
        t0 = time.time()
        print(f"\nTraining model {seed + 1} of {args.seeds}")
        models.append(train_one(reps["train"], feats["val"], evals["val"][0]["label"].to_numpy(),
                                seed, args.epochs, args.patience))
        print(f"    took {time.time() - t0:.0f}s")

    methods = ["model", "rom_rule"]
    all_rows = []
    for s in EVAL_SPLITS:
        df, kps = evals[s]
        df = df.copy()
        df["split"] = s
        df["model_prob"] = predict_cnn(models, feats[s])
        df["model"] = (df["model_prob"] > 0.5).astype(int)
        df["rom_rule"] = predict_rom(df, kps, thr).astype(int)
        all_rows.append(df)
    res = pd.concat(all_rows, ignore_index=True)

    print("\n=== Form classification (correct vs partial range), per split ===")
    print(short_table(res, methods, "split"))
    un = res[res["split"] == "unseen_test"]
    print("\nUnseen people (unseen_test): per-class precision / recall / F1 per exercise")
    print(prf_table(un, methods).to_string(index=False))

    # How partial does a rep have to be before it's caught? (recall on partial reps only)
    part = un[un["label"] == 1].copy()
    part["kept_range"] = pd.cut(part["alpha"], [0.4, 0.5, 0.6, 0.7, 0.8], include_lowest=True)
    print("\nUnseen people: recall on partial reps by how much range was kept (lower = more obvious)")
    print(part.groupby("kept_range", observed=True)[methods].mean().round(3).to_string())

    # Speed test: whole sets replayed slower / faster, then cut into reps again.
    print("\nSpeed test on unseen_test (sets replayed slower / faster):")
    srows = []
    for factor in (0.7, 1.0, 1.3):
        r = cut_reps({"unseen_test": splits["unseen_test"]}, params, speed=factor)["unseen_test"]
        df, kps = fixed_eval_set(r, seed=200)
        df["speed"] = f"{factor:.1f}x"
        df["model"] = (predict_cnn(models, [rep_features(k, e) for k, e in zip(kps, df["exercise"])]) > 0.5)
        df["rom_rule"] = predict_rom(df, kps, thr)
        df[methods] = df[methods].astype(int)
        srows.append(df)
    print(short_table(pd.concat(srows), methods, "speed"))

    # Viewpoint test: simulated single camera in front (0), at 45 deg, and at the side (90),
    # with extra noise along the camera's line of sight, like a monocular tracker.
    print("\nCamera viewpoint test on unseen_test (simulated depth noise from one camera):")
    vrows = []
    for view in (0, 45, 90):
        df, kps = fixed_eval_set(reps["unseen_test"], seed=300, view_deg=view)
        df["view"] = f"{view} deg"
        df["model"] = (predict_cnn(models, [rep_features(k, e) for k, e in zip(kps, df["exercise"])]) > 0.5)
        df["rom_rule"] = predict_rom(df, kps, thr)
        df[methods] = df[methods].astype(int)
        vrows.append(df)
    print(short_table(pd.concat(vrows), methods, "view"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "form_predictions.csv", index=False)
    for i, m in enumerate(models):
        torch.save(m.state_dict(), out / f"form_classifier_seed{i}.pt")
    print(f"\nSaved {out / 'form_predictions.csv'} and {len(models)} model files in {out}")


if __name__ == "__main__":
    main()
