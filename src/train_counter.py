r"""Train the rep counter and compare it with peak detection.

Run from the repo root:
    python src\train_counter.py
It looks for MM-Fit under .\data by default (use --data to point elsewhere).

Prints MAE, off-by-one accuracy and exact accuracy per split and per exercise,
plus a speed test (sets played 30% slower and 30% faster), and writes
results\set_predictions.csv and results\rep_counter_seed*.pt.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from preprocessing import load_dataset
from splits import split_dataset
from build_dataset import find_data_root
from features import resample
import density_model as dm
import peak_baseline

EVAL_SPLITS = ["val", "test", "unseen_test"]


def train_one(train_kp, train_ex, train_y, val_feats, val_y, seed, epochs, patience, batch=8, lr=2e-3):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = dm.RepDensityNet()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    y = torch.tensor(train_y, dtype=torch.float32)
    best, best_state, best_epoch, since = np.inf, None, -1, 0
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(train_kp))
        losses = []
        for i in range(0, len(order), batch):
            idx = order[i:i + batch]
            feats = [dm.set_features(dm.augment(train_kp[j], rng), train_ex[j]) for j in idx]
            x, m = dm.pad_batch(feats)
            pred = model(x, m).sum(1)
            loss = torch.nn.functional.smooth_l1_loss(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(loss.item())
        sched.step()
        val_mae = float(np.mean(np.abs(dm.predict_counts([model], val_feats) - val_y)))
        if val_mae < best - 1e-3:
            best, best_epoch, since = val_mae, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            since += 1
        if epoch % 10 == 0:
            print(f"    epoch {epoch:3d}  train loss {np.mean(losses):.3f}  val MAE {val_mae:.2f}")
        if since >= patience:
            break
    model.load_state_dict(best_state)
    print(f"    best val MAE {best:.2f} at epoch {best_epoch}")
    return model


def metrics(df, col):
    err = (df[col].round() - df["true"]).abs()
    return pd.Series({"MAE": err.mean(), "off_by_one_acc": (err <= 1).mean(), "exact_acc": (err == 0).mean()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="MM-Fit folder, or a parent of it (default: data)")
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--patience", type=int, default=50, help="stop after this many epochs without val improvement")
    ap.add_argument("--seeds", type=int, default=3, help="number of models to train and average")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    root = find_data_root(args.data)   # exits with a clear message if MM-Fit isn't there
    print(f"Loading MM-Fit from {root.resolve()}")
    splits = split_dataset(load_dataset(root))
    kp = {s: [dm.prepare_set(x) for x in splits[s]] for s in splits}
    ex = {s: [x["exercise"] for x in splits[s]] for s in splits}
    y = {s: np.array([x["reps"] for x in splits[s]], np.float32) for s in splits}
    feats = {s: [dm.set_features(k, e) for k, e in zip(kp[s], ex[s])] for s in splits}
    print("Sets: " + ", ".join(f"{s} {len(v)}" for s, v in splits.items()))

    models = []
    for seed in range(args.seeds):
        t0 = time.time()
        print(f"\nTraining model {seed + 1} of {args.seeds}")
        models.append(train_one(kp["train"], ex["train"], y["train"], feats["val"], y["val"],
                                seed, args.epochs, args.patience))
        print(f"    took {time.time() - t0:.0f}s")

    print("\nFitting peak-detection baseline on train sets...")
    params = peak_baseline.fit(splits["train"])

    rows = []
    for s in EVAL_SPLITS:
        pred = dm.predict_counts(models, feats[s])
        peaks = peak_baseline.predict(splits[s], params)
        for i, x in enumerate(splits[s]):
            rows.append({"split": s, "set_id": x["set_id"], "exercise": x["exercise"], "true": x["reps"],
                         "model": pred[i], "peaks": peaks[x["set_id"]]})
    df = pd.DataFrame(rows)
    methods = ["model", "peaks"]

    def table(d, by):
        return pd.concat({m: d.groupby(by, sort=False).apply(metrics, col=m, include_groups=False)
                          for m in methods}, axis=1).round(3).to_string()

    print("\n=== Set-level rep counting ===")
    print(table(df, "split"))
    print("\nUnseen people (unseen_test), per exercise:")
    print(table(df[df["split"] == "unseen_test"], "exercise"))

    # Speed test on unseen people: replay each set slower / faster.
    speed_rows = []
    for factor in (0.7, 1.0, 1.3):
        sk = [resample(k, factor) for k in kp["unseen_test"]]
        pred = dm.predict_counts(models, [dm.set_features(k, e) for k, e in zip(sk, ex["unseen_test"])])
        for i, x in enumerate(splits["unseen_test"]):
            raw = dict(x, keypoints=resample(x["keypoints"], factor))
            speed_rows.append({"speed": f"{factor:.1f}x", "true": x["reps"], "model": pred[i],
                               "peaks": peak_baseline.predict([raw], params)[x["set_id"]]})
    print("\nSpeed test on unseen_test (sets replayed slower / faster):")
    print(table(pd.DataFrame(speed_rows), "speed"))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "set_predictions.csv", index=False)
    for i, m in enumerate(models):
        torch.save(m.state_dict(), out / f"rep_counter_seed{i}.pt")
    print(f"\nSaved {out / 'set_predictions.csv'} and {len(models)} model files in {out}")


if __name__ == "__main__":
    main()
