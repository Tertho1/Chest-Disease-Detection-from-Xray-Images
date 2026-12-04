# Dataset

## Source

| Field | Value |
|---|---|
| Name | Chest X-Ray Dataset (4 categories) |
| Kaggle reference | [`pritpal2873/chest-x-ray-dataset-4-categories`](https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories) |
| Creator | Pritpal Singh |
| Licence | Apache 2.0 |
| Compressed size | ~1.9 GB |
| Task | 4-class single-label classification |
| Classes | COVID-19, normal, pneumonia, tuberculosis |

The dataset is a convenience compilation of public chest X-ray sources. It is suitable for coursework and prototyping, but it is **not** a curated clinical benchmark: labels, provenance, de-duplication, and patient-level metadata are not fully documented.

## Expected directory structure

After `python scripts/download_data.py`:

```text
data/
└── raw/
    └── Chest X_Ray Dataset/
        ├── COVID19/
        ├── NORMAL/
        ├── PNEUMONIA/
        └── TURBERCULOSIS/     # spelling as published
```

`scripts/split_data.py` auto-detects the class root, so the exact top-level folder name is not critical.

## Counts

From the original notebook split:

| Class | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| COVID-19 | 403 | 86 | 87 | 576 |
| Normal | 1,108 | 237 | 238 | 1,583 |
| Pneumonia | 2,991 | 640 | 642 | 4,273 |
| Tuberculosis | 489 | 105 | 106 | 700 |
| **Total** | **4,991** | **1,068** | **1,073** | **7,132** |

Class imbalance is substantial. In the training split, pneumonia is about 7.4× larger than COVID-19 and 6.1× larger than tuberculosis. Accuracy is therefore dominated by pneumonia and normal cases; macro-averaged metrics are more informative.

## Splitting

### Default: image-level random split

```bash
python scripts/split_data.py
```

This mirrors the notebook: 70/15/15, seeded per class. It is **not leakage-safe** because several images from the same patient may land in different splits.

### Recommended: group-aware split

```bash
python scripts/split_data.py --group-aware
```

The pneumonia filenames encode a patient identifier (`person78_bacteria_378.jpeg`), so all images with the same `person<ID>` are kept in one split. Other subsets do not expose a reliable patient ID in the filename, so each file is treated as its own group. This is a best-effort correction, not a substitute for a real patient-level manifest.

## Preprocessing used by the cleaned pipeline

- RGB, 128 × 128 pixels.
- Raw 0–255 values are passed to the model.
- The model's first layer is `Rescaling(1/255)`, so no manual normalisation is needed at inference.
- Training-only augmentation: horizontal flip, rotation ±10%, zoom ±10%.
- Validation/test are not augmented.

## Downloading

`kagglehub` can download public datasets anonymously in many environments, but Kaggle frequently requires authentication. Configure one of:

```bash
# Option 1: kaggle.json from https://www.kaggle.com/settings/account
mkdir -p ~/.kaggle
cp kaggle.json ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

# Option 2: environment variables
export KAGGLE_USERNAME=your_username
export KAGGLE_KEY=your_api_key
```

On Windows PowerShell:

```powershell
$env:KAGGLE_USERNAME = "your_username"
$env:KAGGLE_KEY = "your_api_key"
```

Then:

```bash
python scripts/download_data.py
```

## Why the data is not in this repository

The full dataset is ~1.9 GB and has its own licence. Committing it would bloat the repository and duplicate the upstream distribution. The download script and this document are the reproducible path.

## Known data-quality risks

1. **Patient leakage** across splits if images are split at the file level.
2. **Label noise** from automatic or report-derived labels.
3. **Class imbalance** and possible duplicate images.
4. **Shortcut learning**: laterality markers, text annotations, scanner artefacts, or image borders may correlate with a class.
5. **Demographic bias**: age, sex, and ethnicity metadata are absent, so subgroup performance cannot be measured.
6. **Single-label simplification**: real radiographs often contain multiple findings; this dataset forces one label per image.

Any publication or deployment claim should address these risks explicitly.

## Citation

Please cite the original Kaggle dataset and its upstream sources. The Kaggle page is the authoritative distribution point:

> Pritpal Singh. *Chest X-Ray Dataset (4 categories)*. Kaggle. https://www.kaggle.com/datasets/pritpal2873/chest-x-ray-dataset-4-categories
