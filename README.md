# Chest X-Ray Disease Detection

Four-class classification of chest radiographs into **COVID-19**, **normal**, **pneumonia**, and **tuberculosis** using a small convolutional neural network. This is the original Digital Image Processing (DIP) course assignment, kept as a reproducible baseline for later research.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)

> **Status:** educational prototype. Not a medical device and not validated for clinical use.

## At a glance

| Item | Value |
|---|---|
| Task | 4-class single-label chest X-ray classification |
| Classes | COVID-19, NORMAL, PNEUMONIA, TUBERCULOSIS |
| Input | 128 × 128 RGB, raw 0–255 pixel values |
| Model | 3 conv blocks (32 → 64 → 128) + BatchNorm + max-pool, dense 128 → 64 → 4 |
| Parameters | 512,388 (1.95 MB) |
| Framework | TensorFlow / Keras |
| Baseline | 91.99% test accuracy (recorded in the original notebook) |

## Dataset

| Field | Value |
|---|---|
| Source | [Chest X-Ray Dataset (4 categories)](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories) |
| Licence | Apache 2.0 |
| Size | ~1.9 GB compressed, 7,132 images |
| Layout | `Chest X_Ray Dataset/{COVID19,NORMAL,PNEUMONIA,TURBERCULOSIS}` (spelling as published) |

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| COVID-19 | 403 | 86 | 87 | 576 |
| Normal | 1,108 | 237 | 238 | 1,583 |
| Pneumonia | 2,991 | 640 | 642 | 4,273 |
| Tuberculosis | 489 | 105 | 106 | 700 |
| **Total** | **4,991** | **1,068** | **1,073** | **7,132** |

Class imbalance is severe: in the training split, pneumonia is about 7.4× larger than COVID-19 and 6.1× larger than tuberculosis, so accuracy is dominated by the majority classes and macro-averaged metrics are more informative.

The split is a **random image-level 70/15/15** split, seeded per class. It is not leakage-safe: several images from the same patient can land in different splits. The dataset is also a convenience compilation of public sources, not a curated clinical benchmark — labels, provenance, de-duplication, and patient metadata are not fully documented.

The dataset is **not committed** to this repository; the notebook downloads it at runtime with `kagglehub`, which may require Kaggle credentials.

## Model

```text
Input (128, 128, 3)
  └─ Conv2D(32, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Conv2D(64, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Conv2D(128, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Flatten
  └─ Dense(128, ReLU) → Dropout(0.5)
  └─ Dense(64, ReLU) → Dropout(0.5)
  └─ Dense(4, Softmax)
```

Training: Adam, sparse categorical cross-entropy, batch size 32, 20 epochs, horizontal flip / rotation ±10% / zoom ±10% augmentation.

The original notebook feeds raw 0–255 values to the model but divides images by 255 in the demo cells. That train/serve mismatch is the cause of the poor random-image demo below; a corrected pipeline should put `Rescaling(1/255)` inside the model.

## Results

| Split | Loss | Accuracy |
|---|---:|---:|
| Validation | 0.2650 | 91.20% |
| Test | 0.2618 | **91.99%** |

Per-class validation report:

```text
               precision    recall  f1-score   support

      COVID19       0.98      0.69      0.81        86
       NORMAL       0.89      0.93      0.91       237
    PNEUMONIA       0.97      0.92      0.95       640
TURBERCULOSIS       0.67      1.00      0.80       105

     accuracy                           0.91      1068
    macro avg       0.88      0.88      0.87      1068
 weighted avg       0.93      0.91      0.91      1068
```

- **COVID-19 recall is 0.69**, meaning roughly one in three cases was assigned to another class.
- **Tuberculosis recall is 1.00 but precision is 0.67**, so the model over-predicts tuberculosis — consistent with a small, imbalanced minority class.
- **Macro-F1 (0.87) is the fairer summary** than the pneumonia-dominated weighted average.
- Accuracy alone is misleading; a clinical report would need per-class sensitivity/specificity, AUROC/AUPRC, calibration, and confidence intervals.

Two reproducibility caveats:

1. The notebook sets no seed, saves no checkpoint, and evaluates whatever weights remain after epoch 20. Validation accuracy inside the recorded run swung from 94.29% (epoch 12) to 52.15% (epoch 16). A 2026 re-run on different hardware scored 76.51% on test, so 91.99% is one draw from a high-variance procedure, not a stable baseline.
2. The random-image demo reported only **3/15** correct while the test set reported 91.99%. That gap is the 0–255 vs 0–1 preprocessing bug described above, not a modelling mystery.

## Running the notebook

Open `notebooks/01_chest_xray_baseline.ipynb` in Google Colab or Jupyter. For a local run:

```bash
pip install tensorflow kagglehub matplotlib seaborn scikit-learn opencv-python
```

1. Cell 0 downloads the dataset with `kagglehub` and copies it to `/content/datasets`. On a local machine, change those paths to a directory you control.
2. A GPU runtime is strongly recommended (roughly 40–80 seconds per epoch on a Colab GPU).
3. Under Keras 3, cell 14 fails at `val_ds.class_names` because `cache()` and `prefetch()` return a plain `tf.data.Dataset`. Replace it with the explicit list already used in cell 17:
   ```python
   class_names = ['COVID19', 'NORMAL', 'PNEUMONIA', 'TURBERCULOSIS']
   ```
4. Cells 18–19 install Gradio and call `interface.launch()`, which block the kernel. Skip them for a headless or non-interactive run.

## Limitations

- No external validation, patient-level split, calibration analysis, or subgroup reporting.
- Single-label formulation collapses comorbidities and multiple findings into one class.
- Shortcut learning is possible: laterality markers, text, borders, or scanner artefacts may correlate with a class.
- 128 × 128 resolution is low for subtle findings such as early tuberculosis.
- Demographic metadata (age, sex, ethnicity) is absent, so fairness cannot be assessed.
- Softmax outputs are uncalibrated and should not be read as clinical confidence.

## Disclaimer

This is a course prototype. It must not be used for diagnosis, triage, or treatment decisions. Public chest X-ray datasets carry label noise, selection bias, and demographic imbalance; a high in-distribution accuracy does not imply clinical utility. External validation, calibration, and prospective evaluation are required before any deployment.

## Licence and citation

Code is released under the [MIT License](LICENSE). The dataset is distributed separately by its author under Apache 2.0:

> Pritpal Singh. *Chest X-Ray Dataset (4 categories)*. Kaggle. https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories
