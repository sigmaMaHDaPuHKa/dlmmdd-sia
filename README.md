# Post-Processing-Aware Training for Robust Synthetic Image Source Attribution

Code for our entry to the **DLMMDD @ ICANN 2026 — Synthetic Image Source
Attribution Challenge** (closed-set, 10 text-to-image generators, face images).

The central idea: the hidden test set is produced by applying **1–3 undisclosed
post-processing operators** (compression, resizing, cropping, rotation,
grayscale, blur, learned super-resolution, JPEG-AI) to clean generator outputs.
We **reproduce this degradation chain at the original image resolution, before
the network resize**, as a training augmentation. This single design choice —
not the backbone — is what drives accuracy.

**Result:** EfficientNetV2-S reaches **0.994666 public / 0.986666 private**
leaderboard accuracy. A ConvNeXt-Tiny + EfficientNetV2-S ensemble holds 0.991
balanced accuracy even under three stacked operators.

## Repository layout

```
dlmmdd-sia/
├── best_italy.ipynb                  # FINAL submission model (EfficientNetV2-S, end to end)
├── requirements.txt
├── LICENSE
├── analysis/
│   └── analyze_dataset_artifacts.py  # train/test distribution-shift profiling
└── experiments/
    ├── compare_backbones.py          # ResNet50 / Xception / ConvNeXt / EffV2 + ensembles, per-depth
    ├── augmentation_ablation.py      # clean vs after-resize vs original-res aug; per-operator robustness
    ├── epochs_sweep.py               # hold-out accuracy vs training length
    └── make_figures.py               # regenerates all paper figures from result artifacts
```

## Final model (`best_italy.ipynb`)

EfficientNetV2-S (`tf_efficientnetv2_s.in21k_ft_in1k`, timm) @ 384 px.

| Setting | Value | Setting | Value |
|---|---|---|---|
| Optimizer | AdamW | LR (backbone / head) | 1e-4 / 4e-4 |
| Scheduler | cosine, η_min=1e-6 | Weight decay | 1e-4 |
| Epochs | 15 (full train) | Batch size | 16 |
| Label smoothing | 0.06 | Grad-clip | 1.0 |
| Mixed precision | yes | EMA | disabled |
| TTA | horizontal flip (avg logits) | Seed | 1102 |

The degradation simulation (`TestSetPostProcess`) samples k∈{1,2,3} operators
without replacement and applies them to the **original-size PIL image**, then the
usual resize→crop→normalize follows.

## Reproducing

1. Attach the competition dataset on Kaggle (or set the data path locally) and
   run `best_italy.ipynb` top to bottom — it writes `submission.csv`.
2. Controlled studies: run the scripts in `experiments/` (each is a standalone
   Kaggle GPU kernel; a T4 is sufficient). They emit `*.csv` / `*.json` /
   `*.npy` artifacts.
3. `experiments/make_figures.py` rebuilds every figure in the paper from those
   artifacts. Point it at the result directory via an environment variable:

   ```bash
   DLMMDD_ARTIFACTS=path/to/artifacts DLMMDD_FIGURES=figures \
       python experiments/make_figures.py
   ```

   It expects `artifacts/analysis/` (dataset CSVs), `artifacts/epochs/epoch_curve.csv`,
   and `artifacts/compare/results.json`.

All experiments evaluate on a stratified 10% degraded hold-out (700 images,
seed 1102); the metric is balanced accuracy.

## Environment

```bash
pip install -r requirements.txt
```

Tested with Python 3.10+ and a single NVIDIA T4 (Kaggle).

## Citation

If you use this code, please cite the workshop paper (see the proceedings entry
for DLMMDD @ ICANN 2026).
