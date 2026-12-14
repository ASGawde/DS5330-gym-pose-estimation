# Pose-Based Gym Repetition Counting and Form Assessment

Anish Gawde and Arjun Senthil · DS 5330

## Run the demo

Extract the ZIP and open a terminal in the DS5330 folder. Use Python 3.11 or 3.12 in a fresh environment.

```sh
python -m pip install -r requirements.txt
python demo.py
```

The demo runs on CPU with the included weights and pose sequences. After installing dependencies, it runs offline. No training, Google Drive, webcam or dataset download is required.

For a quick preview, open **Classification.mp4**. It shows attempts 10–12 of the first example at half speed. To run the geometric methods alone, use `python demo.py --rules-only`. To run inference on all 22 CFRep squat clips, use `python demo.py --all`.

## View the predictions

The demo saves a PNG for each recording in `demo_plots/`. Open both plots after running the command. Use `--no-plots` for text only. In Colab, after extracting the ZIP and setting `project` to the DS5330 folder, run this cell.

```python
import subprocess, sys
from pathlib import Path
from IPython.display import Image, display

project = Path(project)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"], cwd=project, check=True)
subprocess.run([sys.executable, "demo.py"], cwd=project, check=True)
for clip in ["squat_front_m1_9_4", "squat_side_w1_12_0"]:
    display(Image(filename=str(project / "demo_plots" / f"{clip}_inference.png"), width=1050))
```

The dots mark the knee-angle dips used by peak detection. The counting CNN assigns each frame a contribution. Adding those contributions gives the orange curve, rounded only at the end of the set. The dashed line counts annotated attempts as they finish. The methods use different points in each squat, so a temporary gap can reflect timing. The CNN processes the full clip and does not locate rep boundaries.

The last plot compares the two form classifiers on judge-timed attempts. Shaded columns show squats the judge rejected. A marker below the cutoff in a shaded column indicates a missed rejection.

## Reading the output

Each example starts with the number of attempts recorded by the judge. Peak detection and the counting CNN each process the full sequence of 12 tracked joints at 30 frames per second. Every attempt counts, including rejected squats.

| CFRep recording | Reference attempts | Peak count | CNN count |
| --- | ---: | ---: | ---: |
| Front view, m1 | 13 | 13 | 12 |
| Side view, w1 | 12 | 13 | 12 |

These are the expected counts from the report run. The script computes predictions from the poses and weights. The cached predictions in the dataset are unused.

Each table row represents one judge-timed squat. The rule checks knee excursion, hip depth and hip extension. The frozen form CNN learned from original and synthetic partial reps on MM-Fit. The tuned CNN also learned from CFRep labels, with the example participant held out. Each CNN averages three seeds. A form score above 0.5 predicts rejection. The printed score is rounded after making the decision.

In the front view, compare attempts 10–12 with the video. The judge rejected all three. The fine-tuned CNN rejected attempt 10 (0.953) and accepted attempts 11 (0.477) and 12 (0.422). The geometric rule caught the first two and missed the third.

## Results from run_0001

The report compares 100 held-out MM-Fit sets, excluding w00, and 22 CFRep squat clips. The demo covers CFRep. Run `python demo.py --all` to see the totals below the individual predictions.

| Method | MM-Fit sets counted exactly | CFRep clips counted exactly |
| --- | ---: | ---: |
| Peak detection | 94/100 | 20/22 |
| Counting CNN | 92/100 | 7/22 |

| Form method | Rejections detected | False rejections | Macro F1 |
| --- | ---: | ---: | ---: |
| Frozen CNN | 0/65 | 0/205 | 0.432 |
| Fine-tuned CNN | 48/65 | 82/205 | 0.603 |
| Three-part rule | 55/65 | 16/205 | 0.872 |

Each of the seven participant groups has its own fine-tuned weights and rule cutoffs. The demo selects the held-out group from the clip name. It groups m32 with m3 as in the report.

## Project files

- `src/` contains pose processing, counting, classification, training and evaluation code.
- `weights/` contains six MM-Fit checkpoints and three fine-tuned checkpoints per held-out participant group. The saved models are from the report run.
- `results/final_eval/` contains CFRep squat poses, annotations, counting settings and participant-specific geometric cutoffs.
- `results/report_tables.zip` contains the saved predictions and tables used for the report figures.
- `results/model_training/`, `results/cnn_external/` and `results/cfrep_transfer/` contain the saved outputs from the three Colab experiments. Training logs include supplementary evaluations. Use `primary_counts.csv` for the 100 sets in the report.
- `notebooks/` contains the full experiments. The demo requirements cover inference only.

To reproduce the experiments, run the algorithmic evaluation locally and the training, external evaluation and transfer notebooks in Colab. These notebooks describe their additional data and runtime requirements and fetch the project code from GitHub in Colab. The figures notebook can also run independently with the supplied report tables, Matplotlib and Jupyter.

1. `algo_final_evaluation.ipynb`
2. `model_training.ipynb`
3. `cnn_external_evaluation.ipynb`
4. `cfrep_form_transfer.ipynb`
5. `report_figures.ipynb`

The training data come from [MM-Fit](https://mmfit.github.io/). The squat examples, judge annotations and video excerpt come from [CFRep](https://github.com/lc-leonardo/CFRep/tree/da6cc27faad9abb49134bd5ae0e7c96915b76f8e). We extracted the pose sequences with MediaPipe BlazePose.
