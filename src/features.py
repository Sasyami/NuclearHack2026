"""Preprocessing functions aligned with inference.py."""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve


def baseline_als(y: np.ndarray, lam: float = 1e5, p: float = 0.01, niter: int = 10) -> np.ndarray:
    """ALS baseline estimator (returns baseline z)."""
    y = np.asarray(y, dtype=np.float64)
    L = len(y)
    D = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(L, L - 2), dtype=np.float64)
    w = np.ones(L, dtype=np.float64)

    for _ in range(niter):
        W = sparse.spdiags(w, 0, L, L)
        Z = (W + lam * D.dot(D.T)).tocsc()
        z = spsolve(Z, w * y)
        w = p * (y > z) + (1 - p) * (y < z)

    return z


def preprocess_spectrum(spectrum: np.ndarray) -> np.ndarray:
    """Same pipeline as inference.py: baseline -> SG(11,3) -> L2."""
    spectrum = np.asarray(spectrum, dtype=np.float64)

    baseline = baseline_als(spectrum)
    spectrum = spectrum - baseline

    spectrum = savgol_filter(spectrum, 11, 3)

    norm = np.linalg.norm(spectrum)
    if norm > 0:
        spectrum = spectrum / norm

    return spectrum.astype(np.float32)


def preprocess_points(df_points):
    """Apply preprocess_spectrum to all point spectra."""
    df_points = df_points.copy()
    df_points["spectrum"] = df_points["spectrum"].apply(preprocess_spectrum)
    return df_points
