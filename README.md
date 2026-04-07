# Raman Inference App 

Ссылка на приложение- https://nuclearhack2026-jd4jskpzq5sq9zxz39mx22.streamlit.app/

Streamlit app for:
- inference with your current point-wise `PCA + SVM` models,
- reverse task (important spectral regions) with RandomForest.

## What is used

- Models are loaded from `program2/models/`:
  - `pca_1500.joblib`
  - `pca_2900.joblib`
  - `svm_1500.joblib`
  - `svm_2900.joblib`
- Training notebook source:
  - `program2/notebook/baseline_svm.ipynb`

## Preprocessing (important)

The app uses your **current preprocessing** from `program2/src/features.py`:
1. ALS baseline correction
2. Savitzky-Golay smoothing `(11, 3)`
3. L2 normalization

This preprocessing is used in:
- Inference tab (point-wise spectra before PCA+SVM)
- Reverse Task tab (before RF-based interpretation)

## Structure

```text
program2/
  app.py
  requirements.txt
  README.md
  models/
    pca_1500.joblib
    pca_2900.joblib
    svm_1500.joblib
    svm_2900.joblib
  notebook/
    baseline_svm.ipynb
  src/
    __init__.py
    parsing.py
    features.py
    predict.py
    interpret.py
```

## Run locally

```bash
cd program2
pip install -r requirements.txt
streamlit run app.py
```

## Tabs

### Inference
1. Upload `.txt` file
2. Choose center
3. Choose region
4. Click `Predict`

Shows:
- predicted class,
- point-wise vote distribution,
- mean spectrum plot.

### Reverse Task
- Loads files from `data/` folder (`control/`, `endo/`, `exo/`)
- Trains RF separately for `center=1500` and `center=2900`
- Shows:
  - feature importance by spectral index,
  - top-k important indices,
  - grouped important ranges,
  - class mean spectra with highlighted ranges,
  - summary table.
