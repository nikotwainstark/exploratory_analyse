"""Streaming spectral accumulator shared by stage01 (binary partition) and
stage02 (quartile partition).

Two functions:

* `accumulate_per_patient_spectra` — per-(patient, bin) reservoir; epi-larger
  cores naturally contribute more pixels. Cheap and simple.

* `accumulate_per_patient_spectra_stratified` — **stratified by core**: a
  separate reservoir per (patient, bin, core), then each core contributes
  `sample_cap // k_pb` pixels (k_pb = cores contributing to that (patient,
  bin)) so no single core dominates a bin's mean. Also returns a `cloud`
  subsample per (patient, bin) of `cloud_cap` rows for pixel-cloud PCA.

The stratified version is used by stage01/02; the simple version is kept for
future stages that just want a weighted mean.
"""
from __future__ import annotations
from typing import Callable

import numpy as np
import pandas as pd

from .io import iter_cores, load_core_triplet


def _reservoir_update_buf(
    buf: np.ndarray,
    n_filled: int,
    n_seen: int,
    new_pixels: np.ndarray,
    sample_cap: int,
    rng: np.random.Generator,
) -> tuple[int, int]:
    """Update reservoir buffer in-place. Returns (new n_filled, new n_seen).

    Algorithm R for streaming reservoir sampling:
      Phase 1 — fill remaining capacity.
      Phase 2 — for each remaining new pixel i (1-indexed within the batch),
                with probability `sample_cap / n_seen_at_that_point` it
                replaces a random slot in the buffer. Vectorised: precompute
                accept mask and the replacement slots, then apply.
    """
    n_new = new_pixels.shape[0]
    if n_new == 0:
        return n_filled, n_seen

    if n_filled < sample_cap:
        take = min(n_new, sample_cap - n_filled)
        buf[n_filled : n_filled + take] = new_pixels[:take]
        n_filled += take
        n_seen += take
        new_pixels = new_pixels[take:]
        n_new -= take

    if n_new > 0:
        seen_at_each = n_seen + np.arange(1, n_new + 1)
        accept = rng.random(n_new) < (sample_cap / seen_at_each)
        idx_accept = np.where(accept)[0]
        if idx_accept.size > 0:
            slots = rng.integers(0, sample_cap, size=idx_accept.size)
            buf[slots] = new_pixels[idx_accept]
        n_seen += n_new

    return n_filled, n_seen


def accumulate_per_patient_spectra(
    manifest: pd.DataFrame,
    bin_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_bins: int,
    n_wavenumbers: int,
    cache_maps: bool = False,
    downsample_factor: int = 1,
    sample_pixels_per_bin: int | None = 5000,
    rng_seed: int = 42,
) -> tuple[
    dict[tuple[int, int], dict],
    dict[int, list[tuple[str, np.ndarray, np.ndarray]]] | None,
]:
    """Stream cores, bin pixels with `bin_fn`, accumulate per-(patient, bin).

    If `sample_pixels_per_bin` is an int, each (patient, bin) cell is
    reservoir-sampled to at most that many pixels (mean is then the sample
    mean — unbiased, slightly noisier than the full mean).

    Returns
    -------
    accum : {(patient_id, bin_idx): {
        "sum":        (n_wavenumbers,) float,
        "n_seen":     int,
        "n_sampled":  int,
    }}
        mean = sum / n_sampled (n_sampled == n_seen when no sampling)
    patient_maps : {patient_id: [(core_id, od, epi)...]} or None.
    """
    accum: dict[tuple[int, int], dict] = {}
    patient_maps: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] | None = (
        {} if cache_maps else None
    )

    sample_cap = sample_pixels_per_bin
    use_sampling = sample_cap is not None and sample_cap > 0
    rng = np.random.default_rng(rng_seed) if use_sampling else None
    buffers: dict[tuple[int, int], np.ndarray] = {}  # only used when sampling

    for rec in iter_cores(manifest, include_excluded=False):
        triplet = load_core_triplet(rec, downsample_factor=downsample_factor)
        if triplet is None:
            continue
        hs, epi, od = triplet
        nonzero_spectra = np.any(hs != 0, axis=2)
        valid_pixels = epi & np.isfinite(od) & nonzero_spectra
        if cache_maps and patient_maps is not None:
            patient_maps.setdefault(rec.patient_id, []).append(
                (rec.core_id, od.copy(), epi.copy())
            )
        if not valid_pixels.any():
            continue
        labels = bin_fn(od, epi & nonzero_spectra)
        spectra = hs[valid_pixels].astype(np.float64)
        labels_at_valid = labels[valid_pixels]

        for b in range(n_bins):
            mask = labels_at_valid == b
            if not mask.any():
                continue
            key = (rec.patient_id, b)
            new_pixels = spectra[mask]

            if not use_sampling:
                entry = accum.setdefault(
                    key,
                    {"sum": np.zeros(n_wavenumbers),
                     "n_seen": 0, "n_sampled": 0},
                )
                entry["sum"] += new_pixels.sum(axis=0)
                n_new = int(mask.sum())
                entry["n_seen"] += n_new
                entry["n_sampled"] += n_new
            else:
                if key not in buffers:
                    buffers[key] = np.zeros(
                        (sample_cap, n_wavenumbers), dtype=np.float64
                    )
                    accum[key] = {"sum": None, "n_seen": 0, "n_sampled": 0}
                n_filled = accum[key]["n_sampled"]
                n_seen = accum[key]["n_seen"]
                n_filled, n_seen = _reservoir_update_buf(
                    buffers[key], n_filled, n_seen, new_pixels, sample_cap, rng
                )
                accum[key]["n_sampled"] = n_filled
                accum[key]["n_seen"] = n_seen

    # Finalise sums for the sampling path
    if use_sampling:
        for key, buf in buffers.items():
            n_filled = accum[key]["n_sampled"]
            accum[key]["sum"] = buf[:n_filled].sum(axis=0)

    return accum, patient_maps


def pooled_from_accum(
    accum: dict[tuple[int, int], dict], n_bins: int, n_wavenumbers: int
) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """Collapse a per-(patient, bin) accumulator to per-bin pooled means
    (uses the sampled sums, i.e. mean = sum / n_sampled)."""
    sums = {b: np.zeros(n_wavenumbers) for b in range(n_bins)}
    counts = {b: 0 for b in range(n_bins)}
    for (_pid, b), cell in accum.items():
        sums[b] += cell["sum"]
        counts[b] += cell["n_sampled"]
    means = {b: sums[b] / max(counts[b], 1) for b in range(n_bins)}
    return means, counts


def accumulate_per_patient_spectra_stratified(
    manifest: pd.DataFrame,
    bin_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_bins: int,
    n_wavenumbers: int,
    cache_maps: bool = False,
    downsample_factor: int = 1,
    sample_pixels_per_bin: int = 5000,
    pca_cloud_pixels_per_bin: int = 200,
    rng_seed: int = 42,
) -> tuple[
    dict[tuple[int, int], dict],
    dict[int, list[tuple[str, np.ndarray, np.ndarray]]] | None,
]:
    """**Stratified-by-core** spectral accumulator.

    Phase 1 (streaming): per-(patient, bin, **core**) reservoir of cap
    `sample_pixels_per_bin`. Each core's contribution to that cell is an
    unbiased sample of its own pixels.

    Phase 2 (post-stream): for each (patient, bin), find `k_pb` =
    contributing cores; each core contributes the first
    `min(reservoir_filled, sample_pixels_per_bin // k_pb)` rows of its
    reservoir, so every core ends up with the same quota (or fewer if it
    didn't see enough pixels). The concatenation is the final stratified
    sample used for both the mean and the PCA cloud.

    Returns
    -------
    accum : {(pid, b): {
        "sum":        (n_wavenumbers,) float64,
        "n_seen":     int,
        "n_sampled":  int,                # final stratified size
        "k_cores":    int,                # contributing cores
        "cloud":      (≤cloud_cap, n_wavenumbers) float32 subsample,
    }}
    patient_maps : optional cache (see other accumulator).
    """
    rng = np.random.default_rng(rng_seed)
    sample_cap = int(sample_pixels_per_bin)
    cloud_cap = int(pca_cloud_pixels_per_bin)
    if sample_cap <= 0:
        raise ValueError(
            "sample_pixels_per_bin must be > 0 for the stratified accumulator"
        )

    # per (pid, b, core_id) reservoir
    core_buffers: dict[tuple[int, int, str], np.ndarray] = {}
    core_filled: dict[tuple[int, int, str], int] = {}
    core_seen: dict[tuple[int, int, str], int] = {}
    patient_maps: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] | None = (
        {} if cache_maps else None
    )

    for rec in iter_cores(manifest, include_excluded=False):
        triplet = load_core_triplet(rec, downsample_factor=downsample_factor)
        if triplet is None:
            continue
        hs, epi, od = triplet
        nonzero_spectra = np.any(hs != 0, axis=2)
        valid_pixels = epi & np.isfinite(od) & nonzero_spectra
        if cache_maps and patient_maps is not None:
            patient_maps.setdefault(rec.patient_id, []).append(
                (rec.core_id, od.copy(), epi.copy())
            )
        if not valid_pixels.any():
            continue
        labels = bin_fn(od, epi & nonzero_spectra)
        spectra = hs[valid_pixels].astype(np.float32)
        labels_at_valid = labels[valid_pixels]

        for b in range(n_bins):
            mask = labels_at_valid == b
            if not mask.any():
                continue
            new_pixels = spectra[mask]
            key = (rec.patient_id, b, rec.core_id)
            if key not in core_buffers:
                core_buffers[key] = np.zeros(
                    (sample_cap, n_wavenumbers), dtype=np.float32
                )
                core_filled[key] = 0
                core_seen[key] = 0
            new_filled, new_seen = _reservoir_update_buf(
                core_buffers[key],
                core_filled[key],
                core_seen[key],
                new_pixels,
                sample_cap,
                rng,
            )
            core_filled[key] = new_filled
            core_seen[key] = new_seen

    # Phase 2: stratify per (pid, b)
    cores_by_cell: dict[tuple[int, int], list[str]] = {}
    for (pid, b, core_id) in core_buffers:
        cores_by_cell.setdefault((pid, b), []).append(core_id)

    accum: dict[tuple[int, int], dict] = {}
    for (pid, b), contributing_cores in cores_by_cell.items():
        k_pb = len(contributing_cores)
        quota_per_core = sample_cap // k_pb
        chunks = []
        total_seen = 0
        for core_id in contributing_cores:
            buf = core_buffers[(pid, b, core_id)]
            take = min(quota_per_core, core_filled[(pid, b, core_id)])
            if take > 0:
                chunks.append(buf[:take])
            total_seen += core_seen[(pid, b, core_id)]
        if not chunks:
            continue
        final_sample = np.concatenate(chunks, axis=0)
        # PCA cloud subsample
        if cloud_cap > 0 and final_sample.shape[0] > cloud_cap:
            idx = rng.choice(final_sample.shape[0], cloud_cap, replace=False)
            cloud = final_sample[idx].copy()
        else:
            cloud = final_sample.copy()
        accum[(pid, b)] = {
            "sum": final_sample.astype(np.float64).sum(axis=0),
            "n_seen": int(total_seen),
            "n_sampled": int(final_sample.shape[0]),
            "k_cores": int(k_pb),
            "cloud": cloud,
        }

    return accum, patient_maps
