# Notebooks

`01_chest_xray_baseline.ipynb` is the original Digital Image Processing course assignment, preserved for provenance.

It is a Google Colab notebook and expects:

- `/content/datasets/` as the working data directory;
- `kagglehub` and a Kaggle account;
- a GPU runtime for reasonable training time.

The notebook is intentionally left close to its submitted form. Known issues are documented in [`../docs/RESULTS.md`](../docs/RESULTS.md):

- training used raw 0–255 pixels, but the demo divided by 255;
- the split is image-level, not patient-level;
- the final random-image cell is therefore not a reliable estimate of model quality.

For the cleaned pipeline, use the scripts in [`../src/`](../src/) instead.
