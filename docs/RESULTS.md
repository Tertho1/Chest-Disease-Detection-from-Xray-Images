# Baseline results

These numbers are transcribed from the original Colab notebook, [`notebooks/01_chest_xray_baseline.ipynb`](../notebooks/01_chest_xray_baseline.ipynb). They describe the assignment baseline, not the cleaned pipeline in `src/`.

## Setup

| Setting | Value |
|---|---|
| Split | Random image-level 70/15/15 (`random.seed(42)`) |
| Train / val / test | 4,991 / 1,068 / 1,073 images |
| Input | 128 × 128 × 3, raw 0–255 values |
| Augmentation | Horizontal flip, rotation ±10%, zoom ±10% |
| Optimizer | Adam (default learning rate) |
| Loss | Sparse categorical cross-entropy |
| Batch size | 32 |
| Epochs | 20 |
| Model | 3 conv blocks (32/64/128) + BN + max-pool, dense 128 → 64 → 4 |
| Parameters | 512,388 (1.95 MB) |

## Headline metrics

| Split | Loss | Accuracy |
|---|---:|---:|
| Validation | 0.2650 | 91.20% |
| Test | 0.2618 | **91.99%** |

Training accuracy reached 95.81% at epoch 20. Validation accuracy peaked at 94.29% at epoch 12 and then fluctuated sharply (for example 52.15% at epoch 16), which is a symptom of an unstable validation regime and a small, imbalanced validation set.

## Per-class validation report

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

### Interpretation

- **COVID-19 recall is the weakest clinically relevant number: 0.69.** Roughly one in three COVID-19 cases in the validation set was assigned to another class.
- **Tuberculosis recall is 1.00 but precision is 0.67.** The model over-predicts tuberculosis, which is consistent with a small, imbalanced class and a decision boundary biased toward the minority label.
- **Pneumonia dominates the aggregate.** With 640 of 1,068 validation images, pneumonia drives the weighted average. Macro-F1 (0.87) is the fairer summary.
- **Accuracy alone is misleading.** A clinically useful report should include per-class sensitivity/specificity, AUROC/AUPRC, calibration, and confidence intervals.

## The 3/15 random-image demo

The notebook's random-image cell reported only **3 correct predictions out of 15**, while the test-set evaluation reported 91.99%. This is not a contradiction in the model; it is a preprocessing bug:

- Training used raw 0–255 pixel values (no rescaling layer).
- The random-image demo loaded each image and divided by 255.
- The Gradio demo also passed 0–1 values to the model.

The cleaned pipeline fixes this by placing `Rescaling(1/255)` inside the model, so every path uses the same contract.

## Why the cleaned pipeline will not reproduce these exact numbers

The refactored code intentionally changes four things:

1. input rescaling is part of the model;
2. class weights are optional but enabled by default;
3. `--group-aware` splitting is available (and recommended);
4. augmentation is applied per epoch rather than being cached after one random transform.

Use the original notebook to reproduce the recorded baseline. Use `src/` for a cleaner, better-documented experiment.

## Reproducing the original notebook

1. Open `notebooks/01_chest_xray_baseline.ipynb` in Google Colab or Jupyter.
2. The notebook expects `/content/datasets/` and downloads the data with `kagglehub`.
3. Runtime: a GPU runtime is strongly recommended (roughly 40–80 seconds per epoch on the original Colab GPU).
4. The notebook installs Gradio at the end and launches a public share link.
