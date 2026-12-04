# Model card

## Model details

| Field | Value |
|---|---|
| Name | `chest_xray_cnn` |
| Version | 1.0.0 (baseline) |
| Type | Supervised convolutional neural network |
| Framework | TensorFlow / Keras |
| Input | RGB chest radiograph, 128 × 128 × 3, 0–255 values |
| Output | Softmax over 4 classes: COVID-19, normal, pneumonia, tuberculosis |
| Parameters | ~512k (1.95 MB) |
| Preprocessing | Built-in `Rescaling(1/255)` |
| Training data | Kaggle 4-category chest X-ray dataset (Apache 2.0) |
| Licence | MIT (code); dataset under Apache 2.0 |

### Architecture

```text
Input (128, 128, 3)
  └─ Rescaling(1/255)
  └─ Conv2D(32, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Conv2D(64, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Conv2D(128, 3×3, ReLU) → BatchNorm → MaxPool(3×3)
  └─ Flatten
  └─ Dense(128, ReLU) → Dropout(0.5)
  └─ Dense(64, ReLU) → Dropout(0.5)
  └─ Dense(4, Softmax)
```

The architecture is intentionally identical to the original assignment so that the baseline remains comparable. The only functional change is the input rescaling layer.

## Intended use

- Teaching digital image processing and introductory medical-image classification.
- Reproducing and critiquing a small 4-class baseline.
- A starting point for research on imbalance, domain shift, calibration, and explainability.

## Out-of-scope use

- Clinical diagnosis, triage, or treatment decisions.
- Screening programmes without regulatory approval and prospective validation.
- Any use on identifiable patient data or in a public demo without a data-processing agreement.
- Claims about COVID-19, pneumonia, or tuberculosis status from a single radiograph.

## Training

- Optimizer: Adam (1e-3 in the cleaned pipeline).
- Loss: sparse categorical cross-entropy.
- Batch size: 32.
- Epochs: 20 in the baseline; early stopping and LR reduction in the cleaned pipeline.
- Augmentation: horizontal flip, rotation, zoom (training only).
- Class weighting: optional, enabled by default in `src/train.py`.

## Evaluation

The baseline is evaluated on an in-distribution validation/test split. See [RESULTS.md](RESULTS.md).

Key caveats:

- No external validation.
- No patient-level split in the original baseline.
- No calibration analysis.
- No subgroup analysis.
- No correction for multiple comparisons or confidence intervals.

## Limitations

1. **Small, imbalanced dataset.** Tuberculosis and COVID-19 are minority classes.
2. **Single-label formulation.** Comorbidities and multiple findings are collapsed into one label.
3. **Potential leakage.** Multiple images per patient can cross splits unless `--group-aware` is used.
4. **Shortcut learning.** The model may rely on borders, markers, or acquisition artefacts.
5. **Preprocessing sensitivity.** The original notebook had a train/serve mismatch; the cleaned model fixes it.
6. **No uncertainty estimate.** Softmax probabilities are not calibrated and should not be read as clinical confidence.
7. **No demographic metadata.** Fairness across sex, age, and ethnicity cannot be assessed.
8. **Resolution.** 128 × 128 is low for subtle findings such as early tuberculosis or pneumothorax.

## Ethical considerations

Chest X-ray datasets can encode historical inequities in access, labelling, and imaging equipment. A model trained on such data can reproduce and amplify those inequities. Any extension should include:

- patient-level and site-level splitting;
- external validation on a population different from the training data;
- subgroup reporting when metadata are available;
- calibration and abstention;
- clinician review of errors and explanations;
- clear communication of uncertainty to users.

## Maintenance

This is a static research artifact. Issues and pull requests are welcome, but the model is not maintained as a clinical product.
