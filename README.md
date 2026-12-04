# Chest X-Ray Disease Detection

Four-class classification of chest radiographs into **COVID-19**, **pneumonia**, **tuberculosis**, and **normal** using digital image processing and a convolutional neural network.

This repository turns a Digital Image Processing (DIP) theory-course assignment into a reproducible, extensible research project. It contains the original notebook, a cleaned training/evaluation pipeline, a Gradio demo, and a literature-backed research-scope document.

[![CI](https://github.com/Tertho1/Chest-Disease-Detection-from-Xray-Images/actions/workflows/ci.yml/badge.svg)](https://github.com/Tertho1/Chest-Disease-Detection-from-Xray-Images/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> **Status:** educational/research prototype. Not a medical device and not validated for clinical use.

---

## At a glance

| Item | Value |
|---|---|
| Task | 4-class single-label chest X-ray classification |
| Classes | COVID-19, NORMAL, PNEUMONIA, TUBERCULOSIS |
| Input | 128 × 128 RGB |
| Model | 3-block CNN (32 → 64 → 128 filters) + BatchNorm + dropout |
| Framework | TensorFlow / Keras |
| Baseline test accuracy | **91.99%** (recorded in the original notebook) |
| Dataset | [Kaggle: Chest X-Ray Dataset (4 categories)](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories), Apache-2.0 |
| Demo | Gradio |

---

## Results recorded in the original notebook

The original Colab run used a random 70/15/15 image-level split, 20 epochs, Adam, sparse categorical cross-entropy, and no input rescaling.

| Split | Images | Accuracy | Loss |
|---|---:|---:|---:|
| Train | 4,991 | 95.81% (final epoch) | 0.1241 |
| Validation | 1,068 | 91.20% | 0.2650 |
| Test | 1,073 | **91.99%** | 0.2618 |

Per-class validation report:

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| COVID-19 | 0.98 | 0.69 | 0.81 | 86 |
| NORMAL | 0.89 | 0.93 | 0.91 | 237 |
| PNEUMONIA | 0.97 | 0.92 | 0.95 | 640 |
| TUBERCULOSIS | 0.67 | 1.00 | 0.80 | 105 |
| **Macro avg** | **0.88** | **0.88** | **0.87** | **1,068** |

The headline accuracy hides the two clinically important weaknesses: **low COVID-19 recall (0.69)** and **low tuberculosis precision (0.67)**. See [docs/RESULTS.md](docs/RESULTS.md) for the full report and discussion.

---

## Dataset

The full dataset is downloaded at runtime and is **not committed** to this repository.

- **Source:** [`pritpal2873/chest-x-ray-dataset-4-categories`](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories)
- **Licence:** Apache 2.0
- **Size:** ~1.9 GB
- **Images:** 7,132 after the original split (4,991 train + 1,068 validation + 1,073 test)
- **Class counts (train):** COVID-19 403, NORMAL 1,108, PNEUMONIA 2,991, TUBERCULOSIS 489
- **Folder name in the source data:** `TURBERCULOSIS` (sic)

Class imbalance is severe: pneumonia has roughly 7× more training images than COVID-19 and 6× more than tuberculosis. The cleaned pipeline supports class weighting and patient-group-aware splitting. More details: [docs/DATASET.md](docs/DATASET.md).

---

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
│   ├── RESULTS.md
│   └── RESEARCH_SCOPE.md              # recent literature + future directions
├── results/                           # generated metrics and figures
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```

---

## Quickstart

### 1. Create an environment

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Download the data

```bash
python scripts/download_data.py
```

This uses `kagglehub` and places the raw data in `data/raw/`. Kaggle authentication may be required; see [docs/DATASET.md](docs/DATASET.md).

### 3. Create a split

```bash
# Recommended: group images by patient ID where the filename encodes one
python scripts/split_data.py --group-aware

# Exact-style reproduction of the notebook (image-level random split)
python scripts/split_data.py
```

### 4. Train

```bash
python -m src.train --class-weights --epochs 20
```

Artifacts are written to `artifacts/` and `results/`.

### 5. Evaluate

```bash
python -m src.evaluate --split test
```

This writes:

- `results/classification_report.txt`
- `results/confusion_matrix.png`
- `results/metrics.json`

### 6. Run the demo

```bash
python -m src.app
```

The Gradio app reports the top-3 class probabilities for an uploaded radiograph.

### 7. Single image from the command line

```bash
python -m src.predict path/to/chest_xray.jpeg
```

---

## What the cleaned pipeline fixes

The original notebook is retained for provenance. The refactored pipeline changes four things:

1. **Preprocessing consistency.** The notebook trained on raw 0–255 pixel values but its random-image demo divided by 255, so the demo received a different input distribution. The refactored model contains a `Rescaling(1/255)` layer, so training and inference share one preprocessing contract.
2. **Class imbalance.** Optional class weights up-weight COVID-19 and tuberculosis.
3. **Patient leakage.** `scripts/split_data.py --group-aware` keeps all images with the same `person<ID>` prefix in a single split.
4. **Evaluation depth.** The evaluation script reports per-class precision/recall/F1, macro and weighted averages, a confusion matrix, and a machine-readable metrics file.

Because of these changes, the refactored pipeline will not reproduce 91.99% exactly. The number above is the recorded baseline, not a claim about the cleaned code.

---

## Research directions

The project is deliberately small. [docs/RESEARCH_SCOPE.md](docs/RESEARCH_SCOPE.md) surveys 2023–2026 work and turns the limitations into concrete thesis-scale research questions:

- patient-level and external validation;
- chest-specific foundation models and parameter-efficient fine-tuning;
- multi-label, long-tailed, and zero-shot classification;
- vision-language models and report generation;
- calibration, uncertainty, fairness, and explainability;
- federated learning, synthetic data, and edge deployment.

A short list of high-value next steps:

1. Re-run the baseline with a patient-disjoint split and report the performance drop.
2. Replace the from-scratch CNN with a chest-specific encoder (EVA-X, Rad-DINO, BiomedCLIP) and compare under label scarcity.
3. Validate zero-shot on an external tuberculosis cohort (for example TBX11K or a local hospital dataset).
4. Add calibration (ECE, Brier score) and a fixed-sensitivity operating point.
5. Add Grad-CAM **plus** a quantitative attribution check; saliency alone is not evidence of clinical reasoning.
6. Evaluate subgroup gaps before claiming generalisation.

---

## Ethical and clinical disclaimer

- This model is a course/research prototype. It must not be used for diagnosis, triage, or treatment decisions.
- Public chest X-ray datasets carry label noise, selection bias, and demographic imbalance.
- A high in-distribution accuracy does not imply clinical utility. External validation, calibration, and prospective evaluation are required before any deployment.
- Do not upload identifiable patient images to the Gradio demo or any public service.

---

## Citation

If you use this repository, please cite it using [CITATION.cff](CITATION.cff).

## Licence

Code is released under the [MIT License](LICENSE). The dataset is distributed separately under its own Apache 2.0 licence; see [docs/DATASET.md](docs/DATASET.md).
