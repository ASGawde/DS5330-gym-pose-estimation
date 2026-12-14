"""Count squat attempts and compare form decisions on two CFRep recordings."""
import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from features import canonicalize, normalize_shared
from form_baseline import failures, measure_reps
from peak_baseline import find_valleys
from preprocessing import FPS
from signals import shared_angle_signal

DATA = ROOT / "results" / "final_eval"
EXAMPLES = ["squat_front_m1_9_4.mp4", "squat_side_w1_12_0.mp4"]


@lru_cache
def load_models(model_class, prefix):
    """Load the three training seeds once and run them on CPU."""
    import torch

    models = []
    for seed in range(3):
        path = ROOT / "weights" / f"{prefix}{seed}.pt"
        model = model_class()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model.eval())
    return models


def predict(joints, bounds, fold):
    """Count the full set and score each annotated rep with both form classifiers."""
    import density_model as counter
    import train_form as form

    poses = canonicalize(normalize_shared(joints))
    counters = load_models(counter.RepDensityNet, "rep_counter_seed")
    import torch

    # Each seed already divides by FPS. Sum the contributions once, then round.
    x, mask = counter.pad_batch([counter.set_features(poses, "squats")])
    with torch.inference_mode():
        per_seed = torch.stack([model(x, mask)[0] for model in counters])
        density = per_seed.double().mean(dim=0).numpy()

    features = [form.rep_features(poses[a:b], "squats") for a, b in bounds]
    frozen = load_models(form.RepClassifier, "form_classifier_seed")
    tuned = load_models(form.RepClassifier, f"transfer/held_out_{fold}_seed_")
    return density, form.predict_cnn(frozen, features), form.predict_cnn(tuned, features)


def decisions(scores):
    """A mean rejection score above 0.5 counts as a rejection."""
    return [f"{'Reject' if s > 0.5 else 'Accept'} {s:.3f}" for s in scores]


def plot_inference(name, angles, dips, reps, density=None, frozen=None, tuned=None):
    """Show what the counters measure and compare form scores with judge decisions."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    navy, teal, orange = "#193451", "#00796F", "#B7481C"
    seconds = np.arange(len(angles)) / FPS
    neural = density is not None
    fig = Figure(figsize=(11, 9 if neural else 5.5), layout="constrained")
    axes = fig.subplots(4 if neural else 2)
    view = reps["view"].iloc[0].title()
    heading = f"{view} view   /   {len(reps)} attempts   /   Peak count {len(dips)}"
    if neural:
        heading += f"   /   CNN count {int(np.rint(density.sum()))}  ({density.sum():.2f} before rounding)"
    fig.suptitle(heading, fontsize=15, weight="bold", color=navy)
    for ax in axes:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#C4D0DA")
        ax.grid(axis="y", color="#E3EAF0")
        ax.set_axisbelow(True)
        ax.tick_params(colors=navy, length=0, pad=6)
        ax.set_xlim(0, len(angles) / FPS)

    def title(ax, text):
        ax.set_title(text, loc="left", color=navy, fontsize=11, weight="bold", pad=10)

    angle = axes[0]
    title(angle, "Peak detection counts dips in the knee angle")
    angle.plot(seconds, angles, color=navy, lw=1.7)
    angle.scatter(seconds[dips], angles[dips], color=teal, edgecolors="white", s=48, zorder=3)
    angle.set_ylabel("Knee angle (°)")
    angle.margins(y=0.15)

    if neural:
        contribution = axes[1]
        title(contribution, "The counting CNN assigns a fraction of a repetition to each frame")
        contribution.fill_between(seconds, density, color=orange, alpha=0.16)
        contribution.plot(seconds, density, color=orange, lw=1.5)
        contribution.set_ylabel("Reps per frame")
        contribution.set_ylim(bottom=0)

    counts = axes[2 if neural else 1]
    title(counts, "Running count")
    # Step at each detected dip and at the end of each judge interval.
    frames = np.arange(len(angles) + 1)
    counts.step(frames / FPS, np.searchsorted(dips, frames, side="right"),
                where="post", color=teal, lw=2, label="Peak detection")
    if neural:
        counts.plot(frames / FPS, np.r_[0, density.cumsum()], color=orange, lw=2, label="Counting CNN")
    stops = np.sort(reps.stop.to_numpy())
    counts.step(frames / FPS, np.searchsorted(stops, frames, side="right"),
                where="post", color=navy, ls="--", lw=1.3, label="Annotated attempts")
    counts.set_ylabel("Repetitions")
    counts.set_xlabel("Time (seconds)")
    counts.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    counts.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)

    if neural:
        form = axes[3]
        title(form, "Form scores by attempt   /   Shading marks judge rejections")
        numbers = reps.attempt.to_numpy()
        for number in numbers[reps.judge.to_numpy(dtype=bool)]:
            form.axvspan(number-0.48, number+0.48, color="#FBE5DB", zorder=0)
        form.axhline(0.5, ls="--", color=navy, lw=1.2)
        form.scatter(numbers-0.09, frozen, color=teal, s=35, label="Frozen CNN")
        form.scatter(numbers+0.09, tuned, color=orange, marker="^", s=48, label="Fine-tuned CNN")
        form.set(xticks=numbers, xlim=(0.5, numbers[-1]+0.5), ylim=(-0.04, 1.05),
                 yticks=[0, 0.25, 0.5, 0.75, 1], ylabel="Rejection score",
                 xlabel="Attempt number   /   Scores above 0.50 predict rejection")
        form.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1), fontsize=9)

    folder = ROOT / "demo_plots"
    folder.mkdir(exist_ok=True)
    path = folder / (Path(name).stem + ("_inference.png" if neural else "_rules.png"))
    fig.savefig(path, dpi=150, facecolor="white")
    print(f"Plot saved to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rules-only", action="store_true", help="Skip the CNNs and run without PyTorch")
    parser.add_argument("--all", action="store_true", help="Show all 22 squat videos")
    parser.add_argument("--no-plots", action="store_true", help="Print only the prediction tables")
    args = parser.parse_args()
    summary = []
    limits = pd.read_csv(DATA / "cfrep_fold_limits.csv")
    limits = limits.query("rule == 'range_depth_finish'").set_index("held_out")
    with np.load(DATA / "cfrep_squats.npz", allow_pickle=False) as data:
        clips = {c["clip"]: i for i, c in enumerate(json.loads(data["clips"].item()))}
        attempts = pd.DataFrame(json.loads(data["attempts"].item()))
        for name in (clips if args.all else EXAMPLES):
            joints = data[f"pose{clips[name]}"]
            reps = attempts.loc[attempts["clip"] == name].sort_values("attempt")
            bounds = list(zip(reps.start, reps.stop))
            subject = name.split("_")[2]
            fold = "m3" if subject == "m32" else subject

            # The MM-Fit squat counter uses 15% prominence and 0.5 s minimum spacing.
            angles = shared_angle_signal(joints, "squats")["smooth"]
            dips = find_valleys(angles, 0.15, 0.5 * FPS)
            peaks = len(dips)
            cutoffs = limits.loc[fold, ["knee_range", "hip_height", "finish_hip"]].to_dict()
            rejected = failures(measure_reps(joints, bounds), cutoffs).any(axis=1)
            table = pd.DataFrame({
                "Attempt": reps.attempt.to_numpy(),
                "Judge": np.where(reps.judge, "Reject", "Accept"),
                "Rule": np.where(rejected, "Reject", "Accept"),
            })
            print(f"\n{name}  |  {len(reps)} attempts, {int((reps.judge == 0).sum())} accepted by judge")
            counts = f"Peak count {peaks}"
            if not args.rules_only:
                density, frozen, tuned = predict(joints, bounds, fold)
                total = int(np.rint(density.sum()))
                counts += f"  |  CNN count {total}"
                table["Frozen CNN"] = decisions(frozen)
                table["Tuned CNN"] = decisions(tuned)
            if args.all:
                row = {"Peak": int(peaks == len(reps))}
                if not args.rules_only:
                    row["Counting CNN"] = int(total == len(reps))
                truth = reps.judge.to_numpy(dtype=bool)
                methods = {"Rule": rejected.to_numpy()}
                if not args.rules_only:
                    methods.update({"Frozen CNN": frozen > 0.5, "Tuned CNN": tuned > 0.5})
                for method, flags in methods.items():
                    row[method + " caught"] = (flags & truth).sum()
                    row[method + " false"] = (flags & ~truth).sum()
                summary.append(row)
            print(counts)
            print(table.to_string(index=False))
            if not args.no_plots:
                if args.rules_only:
                    plot_inference(name, angles, dips, reps)
                else:
                    plot_inference(name, angles, dips, reps, density, frozen, tuned)

    if args.all:
        totals = pd.DataFrame(summary).sum()
        print(f"\nExact counts across {len(summary)} clips")
        for method in ["Peak", "Counting CNN"]:
            if method in totals:
                print(f"{method}: {totals[method]}/{len(summary)}")
        print("\nForm decisions across all attempts")
        for method in methods:
            caught = totals[method + " caught"]
            false = totals[method + " false"]
            print(f"{method}: {caught} rejections caught, {false} false rejections")


if __name__ == "__main__":
    main()
