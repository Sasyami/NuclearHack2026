"""Reverse task (spectral-importance analysis) for program2 with current preprocessing."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import GroupShuffleSplit

from .features import preprocess_spectrum
from .parsing import build_point_spectra_dataframe


LABEL_MAP = {"control": 0, "endo": 1, "exo": 2}
INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def _group_from_filename(filename: str) -> str:
    stem = Path(filename).stem.lower()
    m = re.search(r"\d+group", stem)
    if m:
        return m.group(0)
    m2 = re.search(r"group\d+", stem)
    return m2.group(0) if m2 else stem


def _region_group(region: str) -> str:
    return region.lower().replace("_left", "").replace("_right", "")


def load_dataset_for_reverse_task(data_root: str | Path) -> pd.DataFrame:
    """Build file-level dataset for RF interpretation (one row per txt file)."""
    data_root = Path(data_root)
    if not data_root.exists():
        raise FileNotFoundError(f"Data path not found: {data_root}")

    rows: list[dict[str, Any]] = []
    for label in ["control", "endo", "exo"]:
        label_dir = data_root / label
        if not label_dir.exists():
            continue

        for file_path in sorted(label_dir.rglob("*.txt")):
            if file_path.stem.endswith("Average"):
                continue

            try:
                df_points = build_point_spectra_dataframe(
                    file_path_or_buffer=file_path,
                    filename=file_path.name,
                    center_override=None,
                    region_override=None,
                )
            except Exception:
                continue

            # Apply CURRENT preprocessing (same as new model)
            spec_arr = np.vstack(df_points["spectrum"].values)
            spec_proc = np.vstack([preprocess_spectrum(s) for s in spec_arr])
            mean_spec = spec_proc.mean(axis=0)

            region = str(df_points.iloc[0]["region"])
            center = int(df_points.iloc[0]["center"])

            rows.append(
                {
                    "file": str(file_path),
                    "label": label,
                    "center": center,
                    "region_group": _region_group(region),
                    "group": _group_from_filename(file_path.name),
                    "mean_spectrum": mean_spec,
                    "n_points": int(len(df_points)),
                    "wave_axis": df_points.attrs.get("wave_axis"),
                }
            )

    if not rows:
        raise ValueError("No valid files parsed for reverse task.")

    return pd.DataFrame(rows)


def group_consecutive(indices: np.ndarray | list[int]) -> list[tuple[int, int]]:
    if len(indices) == 0:
        return []
    idxs = sorted(int(i) for i in indices)
    ranges: list[tuple[int, int]] = []
    start = prev = idxs[0]
    for x in idxs[1:]:
        if x == prev + 1:
            prev = x
        else:
            ranges.append((start, prev))
            start = prev = x
    ranges.append((start, prev))
    return ranges


def train_rf_for_center(
    df_center: pd.DataFrame,
    center_value: int,
    use_region_ohe: bool = True,
    group_col: str = "group",
    top_k: int = 10,
    quantile_threshold: float = 0.90,
    random_state: int = 42,
) -> dict[str, Any]:
    X_spec = np.vstack(df_center["mean_spectrum"].values)
    y = np.array([LABEL_MAP[v] for v in df_center["label"].values], dtype=int)

    region_cols: list[str] = []
    X_full = X_spec
    if use_region_ohe:
        ohe = pd.get_dummies(df_center["region_group"].astype(str), prefix="rg")
        X_full = np.hstack([X_spec, ohe.values.astype(float)])
        region_cols = list(ohe.columns)

    groups = df_center[group_col].astype(str).values
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=random_state)
    tr_idx, te_idx = next(gss.split(X_full, y, groups=groups))

    X_train, X_test = X_full[tr_idx], X_full[te_idx]
    y_train, y_test = y[tr_idx], y[te_idx]

    rf = RandomForestClassifier(
        n_estimators=800,
        max_depth=None,
        min_samples_leaf=1,
        class_weight="balanced_subsample",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    importances = rf.feature_importances_
    n_spec = X_spec.shape[1]
    spec_importances = importances[:n_spec]
    region_importances = importances[n_spec:] if len(region_cols) > 0 else np.array([])

    top_idx = np.argsort(spec_importances)[::-1][:top_k]
    top_df = (
        pd.DataFrame({"spec_idx": top_idx, "importance": spec_importances[top_idx]})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )

    thr = np.quantile(spec_importances, quantile_threshold)
    important_idx = np.where(spec_importances >= thr)[0]
    important_ranges = group_consecutive(important_idx)

    report = classification_report(
        y_test,
        y_pred,
        target_names=[INV_LABEL_MAP[i] for i in range(3)],
        digits=4,
        zero_division=0,
    )

    return {
        "center": int(center_value),
        "model": rf,
        "df_center": df_center.copy(),
        "X_spec": X_spec,
        "y": y,
        "spec_importances": spec_importances,
        "region_cols": region_cols,
        "region_importances": region_importances,
        "top_df": top_df,
        "important_idx": important_idx,
        "important_ranges": important_ranges,
        "test_accuracy": float(accuracy_score(y_test, y_pred)),
        "test_macro_f1": float(f1_score(y_test, y_pred, average="macro")),
        "classification_report": report,
    }


def make_importance_plot(res: dict[str, Any]) -> plt.Figure:
    x_axis = np.arange(res["X_spec"].shape[1])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x_axis, res["spec_importances"], lw=1.4)
    for a, b in res["important_ranges"]:
        ax.axvspan(a, b, alpha=0.2)
    ax.set_title(f"RF spectral importance, center={res['center']}")
    ax.set_xlabel("Spectral index")
    ax.set_ylabel("Importance")
    ax.grid(alpha=0.25)
    return fig


def make_class_spectra_plot(res: dict[str, Any]) -> plt.Figure:
    X_spec = res["X_spec"]
    y = res["y"]
    x_axis = np.arange(X_spec.shape[1])

    fig, ax = plt.subplots(figsize=(10, 4.5))
    for cls_id, cls_name in INV_LABEL_MAP.items():
        mask = y == cls_id
        if mask.sum() == 0:
            continue
        ax.plot(x_axis, X_spec[mask].mean(axis=0), lw=1.5, label=cls_name)

    for a, b in res["important_ranges"]:
        ax.axvspan(a, b, alpha=0.14, color="gray")

    ax.set_title(f"Class mean spectra + important ranges, center={res['center']}")
    ax.set_xlabel("Spectral index")
    ax.set_ylabel("Preprocessed intensity")
    ax.legend()
    ax.grid(alpha=0.25)
    return fig


def summarize_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for res in results:
        rows.append(
            {
                "center": res["center"],
                "test_accuracy": res["test_accuracy"],
                "test_macro_f1": res["test_macro_f1"],
                "top10_indices": res["top_df"]["spec_idx"].tolist(),
                "important_ranges": "; ".join(
                    [f"[{a},{b}]" if a != b else f"[{a}]" for a, b in res["important_ranges"]]
                ),
                "n_spectral_features": int(len(res["spec_importances"])),
                "region_features_used": int(len(res["region_cols"])),
                "region_importance_sum": float(res["region_importances"].sum())
                if len(res["region_cols"]) > 0
                else 0.0,
                "spectral_importance_sum": float(res["spec_importances"].sum()),
            }
        )
    return pd.DataFrame(rows).sort_values("center").reset_index(drop=True)
