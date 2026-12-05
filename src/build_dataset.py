"""Load MM-Fit, check it, and build windowed model inputs for each split.

Run from the repo root:
    python src/build_dataset.py --data data
Writes processed/windows.npz and prints how many sets/windows each split has.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from preprocessing import TARGET_EXERCISES, get_sessions, load_dataset
from splits import SPLITS, split_dataset
from joints import mmfit_to_shared
from features import frame_features, make_windows, feature_names, WINDOW_SECONDS, STEP_SECONDS


def find_data_root(path):
    """Return the folder that directly contains the w00, w01, ... session folders.

    Accepts the folder itself or a parent up to two levels above it
    (e.g. data/ when the zip extracted to data/mm-fit/w00).
    """
    path = Path(path)
    candidates = [path] + [p for p in path.glob("*") if p.is_dir()] + \
                 [p for p in path.glob("*/*") if p.is_dir()]
    for c in candidates:
        if get_sessions(c):
            return c
    sys.exit(f"No MM-Fit sessions found under {path.resolve()}. "
             "Expected folders like w00/ containing w00_pose_3d.npy and w00_labels.csv.")


def count_table(splits):
    rows = []
    for split, samples in splits.items():
        for s in samples:
            rows.append({"split": split, "exercise": s["exercise"], "reps": s["reps"],
                         "frames": len(s["frames"])})
    df = pd.DataFrame(rows)
    sets = df.pivot_table(index="exercise", columns="split", values="reps",
                          aggfunc="count", fill_value=0)
    reps = df.pivot_table(index="exercise", columns="split", values="reps",
                          aggfunc="sum", fill_value=0)
    order = [c for c in ["train", "val", "test", "unseen_test"] if c in sets.columns]
    return df, sets[order], reps[order]


def build_split(samples):
    X, y_reps, y_ex, set_ids, set_reps, starts, set_len = [], [], [], [], [], [], []
    for s in samples:
        feats = frame_features(mmfit_to_shared(s["keypoints"]))
        win, rep_t, st = make_windows(feats, s["reps"], fps=s["fps"])
        if len(win) == 0:
            continue
        X.append(win)
        y_reps.append(rep_t)
        y_ex += [TARGET_EXERCISES.index(s["exercise"])] * len(win)
        set_ids += [s["set_id"]] * len(win)
        set_reps += [s["reps"]] * len(win)
        starts.append(st)
        set_len += [len(feats)] * len(win)
    if not X:
        return None
    return {
        "X": np.concatenate(X),
        "y_reps": np.concatenate(y_reps),
        "y_exercise": np.array(y_ex, dtype=np.int64),
        "set_id": np.array(set_ids),
        "set_reps": np.array(set_reps, dtype=np.int64),
        "window_start": np.concatenate(starts),
        "set_length": np.array(set_len, dtype=np.int64),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder holding the MM-Fit w00..w20 folders (or its parent)")
    ap.add_argument("--out", default="processed/windows.npz")
    args = ap.parse_args()

    root = find_data_root(args.data)
    sessions = get_sessions(root)
    print(f"Data folder: {root.resolve()}")
    print(f"Sessions with pose + labels: {len(sessions)} ({', '.join(sessions)})\n")

    # Step 1: load and check
    dataset = load_dataset(root)
    splits = split_dataset(dataset)
    df, sets, reps = count_table(splits)
    print(f"Sets kept after quality filters: {len(dataset)}")
    print("\nSets per exercise per split:")
    print(sets.to_string())
    print("\nTotal reps per exercise per split:")
    print(reps.to_string())
    print("\nSet length in seconds (all splits):")
    print((df.groupby("exercise")["frames"].describe()[["min", "50%", "max"]] / 30).round(1).to_string())
    unassigned = set(sessions) - {s for v in SPLITS.values() for s in v}
    if unassigned:
        print(f"\nWarning: sessions not in any split: {sorted(unassigned)}")

    # Steps 2 + 3: shared joints, features, windows
    out = {}
    print(f"\nWindows ({WINDOW_SECONDS:g}s long, {STEP_SECONDS:g}s step):")
    for name, samples in splits.items():
        built = build_split(samples)
        if built is None:
            print(f"  {name:12s} 0 windows")
            continue
        print(f"  {name:12s} {len(built['X']):6d} windows, shape {built['X'].shape}")
        for k, v in built.items():
            out[f"{name}_{k}"] = v

    out["feature_names"] = np.array(feature_names())
    out["exercise_names"] = np.array(TARGET_EXERCISES)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f"\nSaved {Path(args.out).resolve()}")


if __name__ == "__main__":
    main()
