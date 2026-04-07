"""TXT parsing and metadata extraction for Raman map inference."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
import pandas as pd


FileLike = str | Path | BytesIO | BinaryIO | TextIO


def extract_file_metadata(filename: str) -> dict[str, int | str | None]:
    """Extract region and center from filename using the same logic as inference.py."""
    basename = Path(filename).stem
    parts = basename.split("_")

    region = parts[0] if len(parts) > 0 else None

    center = None
    for p in parts:
        if p.startswith("center"):
            tail = p.replace("center", "")
            if tail.isdigit():
                center = int(tail)
                break

    return {"region": region, "center": center}


def _read_map_df(file_path_or_buffer: FileLike) -> pd.DataFrame:
    if isinstance(file_path_or_buffer, (str, Path)):
        df = pd.read_csv(
            file_path_or_buffer,
            sep="\t",
            header=None,
            skiprows=1,
            names=["x", "y", "w", "i"],
        )
    else:
        raw = file_path_or_buffer.read()
        if hasattr(file_path_or_buffer, "seek"):
            file_path_or_buffer.seek(0)
        if not isinstance(raw, (bytes, bytearray)):
            raw = str(raw).encode("utf-8", errors="ignore")
        df = pd.read_csv(
            BytesIO(raw),
            sep="\t",
            header=None,
            skiprows=1,
            names=["x", "y", "w", "i"],
        )

    for c in ["x", "y", "w", "i"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["x", "y", "w", "i"]).copy()
    df = df.sort_values(["x", "y", "w"]).reset_index(drop=True)

    if df.empty:
        raise ValueError("Parsed file is empty after cleaning.")

    return df


def build_point_spectra_dataframe(
    file_path_or_buffer: FileLike,
    filename: str,
    center_override: int | None = None,
    region_override: str | None = None,
) -> pd.DataFrame:
    """
    Build point-wise dataframe with one row per (x, y), containing `spectrum` vector.

    Output columns:
    - spectrum: np.ndarray
    - region: str
    - center: int
    - region_cortex: bool
    - region_striatum: bool
    - x, y
    """
    md = extract_file_metadata(filename)
    region = (region_override or md["region"] or "unknown").lower()
    center = int(center_override) if center_override is not None else md["center"]

    if center not in (1500, 2900):
        raise ValueError(
            "Center must be 1500 or 2900. "
            "Provide it manually if filename does not contain centerXXXX."
        )

    df = _read_map_df(file_path_or_buffer)

    rows: list[dict[str, object]] = []
    wave_ref = None
    for (x, y), g in df.groupby(["x", "y"], sort=True):
        g = g.sort_values("w")
        wave = g["w"].to_numpy(dtype=float)
        spectrum = g["i"].to_numpy(dtype=float)

        if wave_ref is None:
            wave_ref = wave
        else:
            if len(wave) != len(wave_ref) or not np.allclose(wave, wave_ref, rtol=1e-6, atol=1e-8):
                raise ValueError("Wave grid mismatch across map points.")

        rows.append(
            {
                "x": float(x),
                "y": float(y),
                "spectrum": spectrum,
                "region": region,
                "center": int(center),
                "region_cortex": region == "cortex",
                "region_striatum": region == "striatum",
            }
        )

    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No point spectra were built from the file.")

    # Keep wave axis in attrs for plotting
    out.attrs["wave_axis"] = wave_ref
    return out


def mean_spectrum_from_points(df_points: pd.DataFrame) -> np.ndarray:
    """Mean spectrum over all map points."""
    X = np.vstack(df_points["spectrum"].values)
    return X.mean(axis=0)
