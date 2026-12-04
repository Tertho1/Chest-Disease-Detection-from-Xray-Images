# Contributing

This is a research/teaching project. Contributions that improve reproducibility, evaluation quality, or documentation are welcome.

## Development setup

```bash
git clone https://github.com/Tertho1/Chest-Disease-Detection-from-Xray-Images.git
cd Chest-XRay-Disease-Detection
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Before opening a pull request

1. Keep changes focused and explain the motivation.
2. Do not commit data, model weights, or generated results.
3. Run the sanity checks:

```bash
python -m compileall -q src scripts
python -c "import json; json.load(open('notebooks/01_chest_xray_baseline.ipynb'))"
```

4. If you change the training pipeline, report the exact command and the resulting metrics.
5. If you add a claim about clinical utility, include external validation and calibration evidence. In-distribution accuracy alone is not sufficient.

## Reporting issues

Please include:

- operating system and Python version;
- TensorFlow version (`python -c "import tensorflow as tf; print(tf.__version__)"`);
- the command you ran;
- the full traceback;
- whether you used the original notebook or the `src/` pipeline.

## Scope

Appropriate contributions include:

- bug fixes and reproducibility improvements;
- better evaluation (calibration, AUPRC, confidence intervals);
- new baselines under a leakage-safe protocol;
- documentation and dataset notes;
- accessibility and usability improvements.

Out of scope:

- claims of clinical deployment without validation;
- uploading identifiable patient data;
- model weights trained on non-public data without a licence.

## Code style

- Python 3.10+.
- Type hints where practical.
- Keep functions small and documented.
- Prefer explicit paths and CLI arguments over hard-coded Colab paths.
