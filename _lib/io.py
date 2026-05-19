"""Manifest + per-core I/O, with optional spatial downsampling.

Dataset paths come from `_lib/datasets.py` — pass `dataset="trial3"` (or any
other registered name / a `DatasetSpec`) to `load_manifest` and
`load_wavenumbers`. A raw `Path` is also accepted for ad-hoc overrides.

Per-core npy files on disk are at FULL resolution (preprocessing_meta.json:
`downsample.factor = 1`). `load_core_triplet(rec, downsample_factor=K)`
applies a K×K mean-pool to (hs, od) and a fraction-≥0.5 threshold to the
epi mask, so downstream code can treat the returned arrays as the
downsampled data. Canonical ds for the PCA pipeline is 4.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from . import constants as C
from .datasets import DatasetSpec, get_dataset


@dataclass(frozen=True)
class CoreRecord:
    core_id: str
    patient_id: int
    hs_path: Path
    epi_mask_path: Path
    od_path: Path

    @property
    def is_excluded(self) -> bool:
        return (
            self.patient_id in C.EXCLUDED_PATIENT_IDS
            or self.core_id in C.EXCLUDED_CORE_IDS
        )


def load_manifest(
    dataset: str | DatasetSpec | None = None,
) -> pd.DataFrame:
    """Load the manifest for the chosen dataset (default = registry default).
    `dataset` accepts a name (e.g. `"trial3"`), a DatasetSpec, or None.
    """
    spec = get_dataset(dataset)
    df = pd.read_excel(spec.manifest)
    df["PATIENT_ID"] = df["PATIENT_ID"].astype(int)
    df["CORE_ID"] = df["CORE_ID"].astype(str)
    return df


def load_wavenumbers(
    dataset: str | DatasetSpec | None = None,
) -> np.ndarray:
    """Load wavenumbers for the chosen dataset. Same argument rules as
    `load_manifest`.
    """
    spec = get_dataset(dataset)
    return np.load(spec.wavenumbers)


def iter_cores(
    manifest: pd.DataFrame, include_excluded: bool = False
) -> Iterator[CoreRecord]:
    """Yield one CoreRecord per row of the manifest."""
    for _, row in manifest.iterrows():
        rec = CoreRecord(
            core_id=str(row["CORE_ID"]),
            patient_id=int(row["PATIENT_ID"]),
            hs_path=Path(row["hs_path"]),
            epi_mask_path=Path(row["epi_mask_path"]),
            od_path=Path(row["masked_IHC_OD_path"]),
        )
        if rec.is_excluded and not include_excluded:
            continue
        yield rec


# ---------------------------------------------------------------------------
# Spatial downsampling helpers
# ---------------------------------------------------------------------------

def avg_pool_2d(arr: np.ndarray, ds: int) -> np.ndarray:
    """Block-mean-pool a 2D or 3D array along its first two axes by factor ds.
    H, W are trimmed to multiples of ds (any remainder is dropped).
    """
    if ds <= 1:
        return arr
    H, W = arr.shape[:2]
    H2, W2 = (H // ds), (W // ds)
    cropped = arr[: H2 * ds, : W2 * ds]
    if arr.ndim == 2:
        return cropped.reshape(H2, ds, W2, ds).mean(axis=(1, 3))
    K = arr.shape[2]
    return cropped.reshape(H2, ds, W2, ds, K).mean(axis=(1, 3))


def avg_pool_mask(mask: np.ndarray, ds: int, threshold: float = 0.5) -> np.ndarray:
    """Pool a bool mask: a downsampled block is True iff ≥ `threshold`
    fraction of its constituent pixels were True. Default 0.5 = majority vote.
    """
    if ds <= 1:
        return mask.astype(bool)
    frac = avg_pool_2d(mask.astype(np.float32), ds)
    return frac >= threshold


def load_core_triplet(
    rec: CoreRecord,
    downsample_factor: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (hs[H,W,K], epi[H,W] bool, od[H,W]) — or None on shape mismatch.

    If `downsample_factor > 1`, the spatial axes are mean-pooled (hs, od) /
    majority-thresholded (epi mask) before being returned. The returned
    arrays look as if the data had been preprocessed at that ds.
    """
    if not (rec.hs_path.is_file() and rec.epi_mask_path.is_file() and rec.od_path.is_file()):
        return None
    hs = np.load(rec.hs_path)
    epi = np.load(rec.epi_mask_path)
    od = np.load(rec.od_path)
    if hs.ndim != 3 or epi.ndim != 2 or od.ndim != 2:
        return None
    if hs.shape[:2] != epi.shape or hs.shape[:2] != od.shape:
        return None
    if downsample_factor and downsample_factor > 1:
        hs = avg_pool_2d(hs.astype(np.float32), downsample_factor)
        od = avg_pool_2d(od.astype(np.float32), downsample_factor)
        epi = avg_pool_mask(epi.astype(bool), downsample_factor)
    return hs.astype(np.float32), epi.astype(bool), od.astype(np.float32)
