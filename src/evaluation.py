"""Evaluate the three counting baselines on MM-Fit's two held-out splits."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import peak_baseline
import threshold_baseline
from preprocessing import load_dataset
from splits import SPLITS


METHODS = ("threshold", "peak", "always_10")
HELD_OUT = ("test", "unseen_test")


def count_metrics(truth, predicted):
    """Compare predicted rep counts with the labels, one set at a time.

    Return the number of sets, mean absolute error (MAE), root mean squared
    error (RMSE), and the fractions counted exactly or within one rep.
    For example, predicting 9 for a 10-rep set is within one rep."""
    errors = np.abs(np.asarray(predicted, dtype=float) - np.asarray(truth, dtype=float))
    return {
        "sets": len(errors),
        "mae": errors.mean(),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "exact_acc": np.mean(errors == 0),
        "within_one_acc": np.mean(errors <= 1),
    }


def evaluate(data):
    """Fit the counters on training sets, then count reps in both test splits.

    Return one row per test set with its label and three predictions:
    the threshold count, the peak count, and a fixed guess of 10."""
    training = load_dataset(data, sessions=SPLITS["train"])
    threshold = threshold_baseline.fit(training)
    peak = peak_baseline.fit(training)
    rows = []
    for split in HELD_OUT:
        for sample in load_dataset(data, sessions=SPLITS[split]):
            rows.append({
                "split": split,
                "session": sample["session"],
                "set_id": sample["set_id"],
                "exercise": sample["exercise"],
                "true": sample["reps"],
                "threshold": threshold_baseline.predict_set(sample, threshold)[0],
                "peak": peak_baseline.predict_set(sample, peak)[0],
                "always_10": 10,
            })
    return pd.DataFrame(rows)


def attach_model_predictions(baselines, model_path):
    """Add saved neural model counts to the matching rows in the baseline table.

    Check that both files describe the same held-out sets and agree on each
    exercise and rep label. Keep the original prediction in neural_raw and
    its rounded whole-rep count in neural for scoring."""
    model = pd.read_csv(model_path)
    model = model.loc[model["split"].isin(HELD_OUT), ["split", "exercise", "set_id", "true", "model"]]
    keys = ["split", "exercise", "set_id", "true"]
    if model["set_id"].duplicated().any() or baselines["set_id"].duplicated().any():
        raise ValueError("Set IDs must be unique within each prediction file")
    joined = baselines.merge(model, on=keys, how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all() or not np.isfinite(joined["model"]).all():
        raise ValueError("Model predictions must match every held-out set, exercise and label")
    # Match train_counter.metrics: score the ensemble after rounding to whole reps.
    joined["neural"] = joined["model"].round().astype(int)
    return joined.rename(columns={"model": "neural_raw"}).drop(columns="_merge")


def summarize(predictions, groups, methods=METHODS):
    """Score each counting method for the groups you want to compare.

    For example, groups=["split", "exercise"] gives one row per method
    for each exercise in each test split."""
    rows = []
    for key, sets in predictions.groupby(groups, sort=False):
        for method in methods:
            rows.append({**dict(zip(groups, key)), "method": method,
                         **count_metrics(sets["true"], sets[method])})
    return pd.DataFrame(rows)


def compare_synthetic_form(path, baselines):
    """Compare Arjun's range rule and classifier on their paired MM-Fit examples.

    Label 1 means a synthetically shortened rep. CFRep's judge decisions have
    a different meaning and belong in the separate CFRep analysis.
    """
    from form_baseline import form_metrics

    data = pd.read_csv(path)
    held = data.loc[data["split"].isin(HELD_OUT)].copy()
    keys = ["split", "exercise", "set_id"]
    pairs = keys + ["rep"]
    if held.empty or held[pairs].isna().any().any():
        raise ValueError("Expected held-out form examples with set and rep IDs")
    if not held[["label", "model", "rom_rule"]].isin([0, 1]).all().all():
        raise ValueError("Form labels and decisions must be 0 or 1")
    if held.groupby(pairs)["label"].size().ne(2).any() or held.duplicated(pairs + ["label"]).any():
        raise ValueError("Each rep needs one original and one synthetic example")
    if set(held["split"]) != set(HELD_OUT) or not pd.MultiIndex.from_frame(
            held[keys]).isin(pd.MultiIndex.from_frame(baselines[keys])).all():
        raise ValueError("Check form prediction split, exercise and set IDs")

    reports = []
    for split, group in held.groupby("split"):
        for exercise, rows in [("all", group), *group.groupby("exercise")]:
            # Use the same binary scoring convention as the real-form report.
            decisions = rows[["label", "rom_rule", "model"]].replace({0: "Accepted", 1: "Rejected"})
            report = form_metrics(decisions["label"], decisions[["rom_rule", "model"]])
            report["label"] = report["label"].map({"Accepted": "original", "Rejected": "partial"})
            reports.append(report.assign(split=split, exercise=exercise))
    return pd.concat(reports, ignore_index=True)


def main():
    """Run the counting comparison and save the per-set predictions and summary tables as CSV files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"),
                        help="MM-Fit directory containing the session folders")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--model-predictions", type=Path,
                        help="set_predictions.csv produced by train_counter.py")
    parser.add_argument("--form-predictions", type=Path,
                        help="Paired original and partial examples from train_form.py")
    args = parser.parse_args()
    predictions = evaluate(args.data)
    prefix = "baseline"
    methods = METHODS
    if args.model_predictions:
        predictions = attach_model_predictions(predictions, args.model_predictions)
        methods = (*methods, "neural")
        prefix = "comparison"
    if args.form_predictions:
        form_summary = compare_synthetic_form(args.form_predictions, predictions)
    summary = summarize(predictions, ["split"], methods)
    by_exercise = summarize(predictions, ["split", "exercise"], methods)
    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out / f"{prefix}_predictions.csv", index=False)
    summary.to_csv(args.out / f"{prefix}_metrics.csv", index=False)
    by_exercise.to_csv(args.out / f"{prefix}_metrics_by_exercise.csv", index=False)
    if args.form_predictions:
        form_summary.to_csv(args.out / "synthetic_form_comparison.csv", index=False)
        print(form_summary[form_summary.exercise == "all"].round(4).to_string(index=False))
    print(summary.round(4).to_string(index=False))
    print(f"Saved predictions and metrics to {args.out.resolve()}")


if __name__ == "__main__":
    main()
