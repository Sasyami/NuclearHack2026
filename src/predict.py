"""Prediction utilities for program2 using PCA+SVM models."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .features import preprocess_points
from .parsing import build_point_spectra_dataframe, mean_spectrum_from_points


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

IDX2LABEL = {0: "control", 1: "endo", 2: "exo"}


@lru_cache(maxsize=1)
def load_models(models_dir: str | Path | None = None) -> dict[str, Any]:
    """Load PCA and SVM models for centers 1500 and 2900."""
    model_dir = Path(models_dir) if models_dir is not None else DEFAULT_MODELS_DIR
    model_dir = model_dir.resolve()

    pca_1500_path = model_dir / "pca_1500.joblib"
    pca_2900_path = model_dir / "pca_2900.joblib"
    svm_1500_path = model_dir / "svm_1500.joblib"
    svm_2900_path = model_dir / "svm_2900.joblib"

    missing = [
        str(p)
        for p in [pca_1500_path, pca_2900_path, svm_1500_path, svm_2900_path]
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError("Missing model files:\n" + "\n".join(missing))

    return {
        "pca_1500": joblib.load(pca_1500_path),
        "pca_2900": joblib.load(pca_2900_path),
        "svm_1500": joblib.load(svm_1500_path),
        "svm_2900": joblib.load(svm_2900_path),
        "models_dir": str(model_dir),
    }


def predict_from_points(df_points: pd.DataFrame, models: dict[str, Any] | None = None) -> dict[str, Any]:
    """Predict class from point-wise spectra using majority vote."""
    if models is None:
        models = load_models()

    if df_points.empty:
        raise ValueError("No point spectra provided.")

    center = int(df_points.iloc[0]["center"])
    if center not in (1500, 2900):
        raise ValueError(f"Invalid center={center}. Expected 1500 or 2900.")

    processed = preprocess_points(df_points)

    X_spec = np.vstack(processed["spectrum"].values)
    cat_cols = ["region_cortex", "region_striatum"]
    X_cat = processed[cat_cols].astype(float).to_numpy()

    if center == 1500:
        pca = models["pca_1500"]
        svm = models["svm_1500"]
    else:
        pca = models["pca_2900"]
        svm = models["svm_2900"]

    X_pca = pca.transform(X_spec)
    X_final = np.hstack([X_pca, X_cat])

    point_preds = svm.predict(X_final)
    point_preds = np.asarray(point_preds).astype(int)

    # majority vote
    values, counts = np.unique(point_preds, return_counts=True)
    pred_id = int(values[np.argmax(counts)])
    pred_label = IDX2LABEL.get(pred_id, str(pred_id))

    mean_spectrum = mean_spectrum_from_points(processed)
    wave_axis = processed.attrs.get("wave_axis")

    class_distribution = {IDX2LABEL.get(int(v), str(int(v))): int(c) for v, c in zip(values, counts)}

    return {
        "predicted_class_id": pred_id,
        "predicted_label": pred_label,
        "center_used": center,
        "region_used": str(processed.iloc[0]["region"]),
        "n_points": int(len(processed)),
        "point_predictions": point_preds,
        "point_distribution": class_distribution,
        "mean_spectrum": mean_spectrum,
        "wave_axis": wave_axis,
    }


def predict_from_file(
    file_path_or_buffer,
    filename: str,
    center: int | None = None,
    region: str | None = None,
    models: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse txt file, preprocess, and predict with majority vote."""
    df_points = build_point_spectra_dataframe(
        file_path_or_buffer=file_path_or_buffer,
        filename=filename,
        center_override=center,
        region_override=region,
    )
    return predict_from_points(df_points, models=models)
