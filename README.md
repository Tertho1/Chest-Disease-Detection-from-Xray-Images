# Chest X-Ray Disease Detection

Four-class classification of chest radiographs into **COVID-19**, **pneumonia**, **tuberculosis**, and **normal** using digital image processing and a convolutional neural network.

This repository turns a Digital Image Processing (DIP) theory-course assignment into a reproducible, extensible project. It contains the original notebook, a cleaned training/evaluation pipeline, and a Gradio demo.

[![CI](https://github.com/Tertho1/Chest-Disease-Detection-from-Xray-Images/actions/workflows/ci.yml/badge.svg)](https://github.com/Tertho1/Chest-Disease-Detection-from-Xray-Images/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> **Status:** educational/research prototype. Not a medical device and not validated for clinical use.

## At a glance

| Item | Value |
|---|---|
| Task | 4-class single-label chest X-ray classification |
| Classes | COVID-19, NORMAL, PNEUMONIA, TUBERCULOSIS |
| Input | 128 × 128 RGB |
| Model | 3-block CNN (32 → 64 → 128 filters) + BatchNorm + dropout |
| Framework | TensorFlow / Keras |
| Baseline | **91.99%** test accuracy (recorded in the original notebook) |
| Dataset | [Kaggle: Chest X-Ray Dataset (4 categories)](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories), Apache-2.0 |

## Results

The original Colab run used a random 70/15/15 image-level split, 20 epochs, Adam, and no input rescaling. It recorded:

| Split | Accuracy | Loss |
|---|---:|---:|
| Validation | 91.20% | 0.2650 |
| Test | **91.99%** | 0.2618 |

Per-class validation: COVID-19 recall **0.69**, tuberculosis precision **0.67**, macro-F1 **0.87**. These are the clinically important weaknesses; see [docs/RESULTS.md](docs/RESULTS.md) for the full report.

## Dataset

The full dataset (~1.9 GB) is downloaded at runtime and is **not committed**.

- **Source:** [`pritpal2873/chest-x-ray-dataset-4-categories`](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories)
- **Licence:** Apache 2.0
- **Images:** 7,132 after the original split (4,991 train + 1,068 validation + 1,073 test)
- **Class counts (train):** COVID-19 403, NORMAL 1,108, PNEUMONIA 2,991, TUBERCULOSIS 489
- **Folder name in the source data:** `TURBERCULOSIS` (sic)

Class imbalance is severe: pneumonia has roughly 7× more training images than COVID-19 and 6× more than tuberculosis. More detail: [docs/DATASET.md](docs/DATASET.md).

## Repository layout

```text
.
├── notebooks/
│   └── 01_chest_xray_baseline.ipynb   # original Colab assignment (preserved)
├── src/
│   ├── config.py                      # paths, constants, display names
│   ├── data.py                        # dataset loading, augmentation, class weights
│   ├── model.py                       # CNN definition (with Rescaling layer)
│   ├── train.py                       # reproducible training entry point
│   ├── evaluate.py                    # test metrics, confusion matrix, JSON report
│   ├── predict.py                     # single-image CLI inference
│   ├── gradcam.py                     # Grad-CAM visualisation
│   └── app.py                         # Gradio demo
├── scripts/
│   ├── download_data.py               # KaggleHub download + copy
│   └── split_data.py                  # stratified / group-aware split
├── docs/
│   ├── DATASET.md
│   ├── MODEL_CARD.md
│   └── RESULTS.md
├── results/                           # generated metrics and figures
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/download_data.py
python scripts/split_data.py --group-aware
python -m src.train --class-weights --epochs 20
python -m src.evaluate --split test
python -m src.app                # Gradio demo
```

Artifacts are written to `artifacts/` and `results/`. For a single image:

```bash
python -m src.predict path/to/chest_xray.jpeg
```

Kaggle authentication may be required for the download; see [docs/DATASET.md](docs/DATASET.md).

## What the cleaned pipeline fixes

- **Preprocessing:** `Rescaling(1/255)` is inside the model, so training, evaluation, and serving share one input contract.
- **Imbalance:** optional class weights up-weight COVID-19 and tuberculosis.
- **Leakage:** `scripts/split_data.py --group-aware` keeps all images from the same patient in one split.
- **Evaluation:** per-class precision/recall/F1, macro and weighted averages, a confusion matrix, and machine-readable metrics.

Because of these changes, the cleaned pipeline will not reproduce 91.99% exactly. The number above is the recorded baseline, not a claim about the cleaned code.

## Disclaimer

This is a course/research prototype. It must not be used for diagnosis, triage, or treatment decisions. Public chest X-ray datasets carry label noise, selection bias, and demographic imbalance. A high in-distribution accuracy does not imply clinical utility; external validation, calibration, and prospective evaluation are required before any deployment.

## Citation and licence

If you use this repository, please cite it using [CITATION.cff](CITATION.cff). Code is released under the [MIT License](LICENSE); the dataset is distributed separately under its own Apache 2.0 licence.
