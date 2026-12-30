# Plant Disease Segmentation Using Pretrained Vision Foundation Models

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HemanthNaiduMarpuri/Plant-Disease-Segmentation-Using-Pretrained-Vision-Foundational-Models/blob/main/V9_Colab.ipynb)

Annotation-efficient plant disease segmentation and severity estimation using pretrained vision foundation models. This project compares **DINOv2 ViT-B/14**, **SAM 2.1 Hiera Tiny**, and **ResNet18** with a shared 448 x 448 segmentation pipeline and nested labeled-data budgets.

## Overview

The system predicts two outputs:

- **Leaf mask:** the projected visible leaf area.
- **Lesion mask:** the diseased area inside the leaf.

Disease severity is calculated as:

```text
Severity (%) = 100 x predicted lesion pixels inside the predicted leaf
                   / predicted leaf pixels
```

An empty predicted leaf produces an undefined severity (`NaN`) rather than zero severity.

## Models

- **DINOv2 ViT-B/14:** primary pretrained foundation-model backbone.
- **SAM 2.1 Hiera Tiny:** pretrained SAM2 image encoder used as a feature extractor, not prompted SAM inference.
- **ResNet18:** conventional pretrained ImageNet comparator.

All models use a progressive convolutional decoder with configurable architecture, loss, freezing, and parameter-efficiency settings.

## Key Features

- Annotation-budget experiments with 1%, 5%, 10%, 25%, 50%, and 100% nested labeled subsets.
- Multiple seeds and shared subset selections across models.
- Validation-based leaf and lesion threshold selection.
- Fixed-threshold and calibrated-threshold evaluation.
- Leaf Dice, lesion Dice/IoU, severity MAE/RMSE, coverage, CCC, Pearson correlation, tolerance boundary F1, and component-level metrics.
- Mixed precision training, early stopping, gradient clipping, checkpointing, overlays, plots, and uncertainty diagnostics.
- Controlled robustness perturbations and test-time flip disagreement.
- Optional independent species/disease holdouts and field-transfer evaluation.
- Compact results export without model weights.

## Repository Files

| File | Description |
|---|---|
| `V9_Colab.ipynb` | End-to-end Google Colab workflow |
| `severity_research_v9_development.zip` | Development source code, tests, metrics, training, and analytics |
| `LICENSE` | MIT license |

## Quick Start

### Run in Google Colab

1. Open [V9_Colab.ipynb](V9_Colab.ipynb) locally or in [Google Colab](https://colab.research.google.com/github/HemanthNaiduMarpuri/Plant-Disease-Segmentation-Using-Pretrained-Vision-Foundational-Models/blob/main/V9_Colab.ipynb).
2. In Colab, select **Runtime > Change runtime type > GPU**.
3. Place `severity_research_v9_development.zip` in `MyDrive`.
4. Place your existing dataset at `MyDrive/leaf-seg`.
5. Run the notebook setup and smoke-test cells.

The notebook defaults to one DINOv2 smoke run with 10% labeled data for one epoch. Optional ablations and the full experiment matrix remain disabled until explicitly enabled.

### Required Data Layout

```text
leaf-seg/
  images/
  masks/          # lesion-only masks
  leaf_masks/     # complete leaf masks
```

The source can also provide `leaf_area/` instead of `leaf_masks/`. All datasets must contain matching image, lesion-mask, and leaf-mask triplets.

Prepared splits use:

```text
train/
  images/
  masks/
  leaf_masks/
val/
  images/
  masks/
  leaf_masks/
test/
  images/
  masks/
  leaf_masks/
```

## Local Setup

The source archive is extracted by the notebook. For a local setup:

```bash
unzip severity_research_v9_development.zip
cd severity_research_v9
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

Core dependencies include PyTorch, torchvision, NumPy, pandas, Pillow, Matplotlib, seaborn, scikit-learn, and SciPy. Official SAM2 support is installed separately in the Colab notebook and requires the SAM2.1 Hiera Tiny checkpoint.

## Training

Run a validation-only pilot:

```bash
python -m training.run \
  --train_dir /data/train \
  --val_dir /data/val \
  --test_dir /data/test \
  --models dinov2 \
  --budgets 10 \
  --seeds 42 \
  --epochs 30 \
  --batch_size 2 \
  --out_dir outputs/pilot
```

Default resolution is 448 x 448. If GPU memory is insufficient, reduce batch size to 1 instead of changing resolution unless that reduction is part of the reported protocol.

Run validation-only ablations:

```bash
python -m training.ablate \
  --train_dir /data/train \
  --val_dir /data/val \
  --test_dir /data/test \
  --out_dir outputs/ablations \
  --variants legacy loss detail progressive \
  --epochs 30
```

Additional variants are available: `no_detail`, `partial`, `no_attention`, `single_layer`, and `no_consistency`.

## Full Experiment

After validation-based architecture and loss selection:

```bash
python -m training.run \
  --train_dir /data/train \
  --val_dir /data/val \
  --test_dir /data/test \
  --models dinov2 sam2_tiny resnet18 \
  --budgets 10 25 50 100 \
  --seeds 42 43 44 \
  --epochs 30 \
  --batch_size 2 \
  --evaluate_test \
  --flops \
  --robustness \
  --uncertainty \
  --out_dir outputs/full_study
```

This is 36 model-budget-seed runs. The notebook also supports 1% and 5% budgets for additional annotation-efficiency analysis.

## Prediction

Predict masks and severity for a new image:

```bash
python -m training.predict \
  --checkpoint outputs/pilot/dinov2_b10_s42_field0/best.pt \
  --image /path/new.jpg \
  --out_dir outputs/new_prediction
```

Prediction exports the original-size masks, an overlay, and a JSON severity result.

## Evaluation Protocol

- **Leaf Dice:** whole-leaf segmentation quality.
- **Lesion Dice/IoU:** diseased-area overlap inside the predicted leaf.
- **Severity MAE/RMSE:** absolute severity error in percentage points; lower is better.
- **Severity coverage:** fraction of images with a valid predicted leaf.
- **CCC/Pearson:** severity agreement and correlation.
- **Fixed 0.5 thresholds:** reported separately from calibrated thresholds.

Use the validation set to choose the architecture, loss, thresholds, and freeze settings. Do not tune those choices on the test set. Threshold-calibrated validation metrics are optimistic; fixed-threshold validation is better for architecture selection.

The full 588-image source pool in the development dataset is an internal benchmark, not an independent external test. A genuinely new labeled data pool is required for confirmatory publication results.

## Data and Split Notes

- Mask pixels outside the reference leaf are clipped for training and evaluation.
- Lesion and leaf masks must use consistent foreground coding; nonzero foreground is not silently converted from palette or grayscale assumptions.
- Exact image duplicates and filename-group overlap are treated as split errors.
- Perceptual near-duplicate candidates are grouped and reported for manual review.
- The V9 grouped split uses 410 training, 88 validation, and 90 test images for the available source pool.
- The V9 split differs from the historical V8 split. V8 should only be used for historical checkpoint checks.
- No verified species/disease metadata is included in the supplied source. Species and disease values must come from verified metadata rather than inferred numeric IDs.
- Independent healthy leaves are not confirmed in the available source.

## Validation Status

The source code includes unit tests for metrics and numerical behavior. The Colab workflow runs unit tests before training. GPU training, pretrained backbone loading, and SAM2 checkpoint setup must be verified in a CUDA-enabled Colab runtime.

No performance improvement is guaranteed or fabricated. Report observed metrics across all models, budgets, and seeds instead of assuming DINOv2 superiority.

## License

Licensed under the [MIT License](LICENSE).
