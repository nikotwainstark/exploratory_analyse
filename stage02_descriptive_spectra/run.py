"""Stage 02 — Descriptive quartile partition (data-driven view).

For each ds factor in `config.yaml::ds_factors`, two streaming passes:
  Pass 1 — collect all valid epi+OD pixel values to compute global quartile
           cutoffs *at this ds* (cutoffs differ from raw to ds=8 because
           spatial averaging changes the OD distribution).
  Pass 2 — accumulate per-(patient, quartile) spectral sums + counts (also
           caches per-patient OD/epi maps for the envelope figures).

Each `outputs/<ds_subdir>/` then receives:
    quartile_bounds.txt
    per_patient_pixel_counts.csv
    mean_spectra_per_patient.csv
    mean_spectra_pooled.csv
    od_envelopes_per_patient/P*.pdf
    mean_spectra_by_quartile.pdf
    quartile_minus_q1.pdf
    mean_spectra_pooled.pdf
    pca_on_quartile_means_{raw,zscored}.pdf
    pca_on_quartile_means_summary.json
    pca_on_quartile_cloud_{raw,zscored}.pdf       (200 px / cell)
    pca_on_quartile_cloud_summary.json

ds=1 -> outputs/raw/, ds>1 -> outputs/ds<N>/. ds=4 is canonical / headline.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import constants as C  # noqa: E402,F401
from _lib.datasets import DEFAULT_DATASET, get_dataset  # noqa: E402
from _lib.io import load_manifest, load_wavenumbers, iter_cores, load_core_triplet  # noqa: E402
from _lib.aggregation import (  # noqa: E402
    accumulate_per_patient_spectra_stratified,
    pooled_from_accum,
)
from _lib.plotting import (  # noqa: E402
    plot_per_patient_spectra_grid,
    plot_pooled_spectra,
    plot_patient_envelope_grid,
    plot_pca_on_means,
    plot_pca_on_pixel_cloud,
)


HERE = Path(__file__).resolve().parent


BIN_SPECS_QUARTILE = [
    {"label": "Q1 (lowest)",  "color": "#2C7FB8", "alpha": 0.6},
    {"label": "Q2",           "color": "#41B6C4", "alpha": 0.6},
    {"label": "Q3",           "color": "#FDAE61", "alpha": 0.6},
    {"label": "Q4 (highest)", "color": "#D7191C", "alpha": 0.6},
]


def make_quartile_bin_fn(quartile_cutoffs: np.ndarray):
    """Closure: given fixed q25/q50/q75 cutoffs, return a (od, valid) → labels
    function in {-1, 0, 1, 2, 3}."""
    def bin_fn(od: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        labels = np.full(od.shape, -1, dtype=np.int8)
        finite = valid_mask & np.isfinite(od)
        if finite.any():
            labels[finite] = np.digitize(od[finite], quartile_cutoffs).astype(np.int8)
        return labels
    return bin_fn


def pass1_collect_od(manifest: pd.DataFrame, ds: int) -> np.ndarray:
    """Return concatenated OD values across all valid epi+nonzero pixels at
    the given ds factor."""
    od_pool = []
    for rec in iter_cores(manifest, include_excluded=False):
        triplet = load_core_triplet(rec, downsample_factor=ds)
        if triplet is None:
            continue
        hs, epi, od = triplet
        nonzero_spectra = np.any(hs != 0, axis=2)
        valid = epi & np.isfinite(od) & nonzero_spectra
        if valid.any():
            od_pool.append(od[valid].astype(np.float32))
    if not od_pool:
        raise RuntimeError(f"Pass 1 (ds={ds}) found no valid epi+OD pixels.")
    return np.concatenate(od_pool)


def run_one_ds(cfg: dict, ds: int, ds_dir: Path, manifest: pd.DataFrame,
               wn: np.ndarray, dataset: str) -> None:
    n_wavenumbers = wn.size
    fig_ext = "pdf" if cfg.get("vector_figures", True) else "png"
    tag = f"{dataset} + ds={ds}"

    # ---------- Pass 1: quartile cutoffs at this ds ----------
    print(f"  Pass 1: gathering OD pool (ds={ds})...")
    od_all = pass1_collect_od(manifest, ds)
    quartile_cutoffs = np.percentile(od_all, [25, 50, 75])
    print(f"  cutoffs (n={od_all.size:,}): "
          f"q25={quartile_cutoffs[0]:.4f}  "
          f"q50={quartile_cutoffs[1]:.4f}  "
          f"q75={quartile_cutoffs[2]:.4f}")
    (ds_dir / "quartile_bounds.txt").write_text(
        f"Global OD quartile cutoffs ({tag}, post-exclusion)\n"
        f"  Computed across {od_all.size:,} valid epi+nonzero pixels\n"
        f"  Q1: OD < {quartile_cutoffs[0]:.6f}\n"
        f"  Q2: {quartile_cutoffs[0]:.6f} <= OD < {quartile_cutoffs[1]:.6f}\n"
        f"  Q3: {quartile_cutoffs[1]:.6f} <= OD < {quartile_cutoffs[2]:.6f}\n"
        f"  Q4: OD >= {quartile_cutoffs[2]:.6f}\n"
    )

    # ---------- Pass 2: stratified-by-core accumulator ----------
    print(f"  Pass 2: accumulating (patient × quartile × core) spectra...")
    bin_fn = make_quartile_bin_fn(quartile_cutoffs)
    sample_cap = cfg.get("sample_pixels_per_bin", 5000)
    cloud_cap = cfg.get("pca_cloud_pixels_per_bin", 200)
    accum, patient_maps = accumulate_per_patient_spectra_stratified(
        manifest=manifest,
        bin_fn=bin_fn,
        n_bins=len(BIN_SPECS_QUARTILE),
        n_wavenumbers=n_wavenumbers,
        cache_maps=True,
        downsample_factor=ds,
        sample_pixels_per_bin=sample_cap,
        pca_cloud_pixels_per_bin=cloud_cap,
    )

    means: dict[tuple[int, int], np.ndarray] = {}
    clouds: dict[tuple[int, int], np.ndarray] = {}
    pixel_count_rows = []
    for (patient_id, quartile_idx), cell in accum.items():
        means[(patient_id, quartile_idx)] = cell["sum"] / max(cell["n_sampled"], 1)
        clouds[(patient_id, quartile_idx)] = cell["cloud"]
        pixel_count_rows.append(
            {"PATIENT_ID": patient_id,
             "quartile": quartile_idx + 1,
             "n_seen": cell["n_seen"],
             "n_sampled": cell["n_sampled"],
             "k_cores": cell["k_cores"]}
        )
    pd.DataFrame(pixel_count_rows).sort_values(["PATIENT_ID", "quartile"]).to_csv(
        ds_dir / "per_patient_pixel_counts.csv", index=False)

    mean_spectra_rows = []
    wn_cols = [f"wn_{int(round(w))}" for w in wn]
    for (patient_id, quartile_idx), mean_spectrum in sorted(means.items()):
        cell = accum[(patient_id, quartile_idx)]
        row = {"PATIENT_ID": patient_id, "quartile": quartile_idx + 1,
               "n_seen": cell["n_seen"], "n_sampled": cell["n_sampled"],
               "k_cores": cell["k_cores"]}
        row.update({wn_cols[k]: float(mean_spectrum[k])
                    for k in range(n_wavenumbers)})
        mean_spectra_rows.append(row)
    pd.DataFrame(mean_spectra_rows).to_csv(
        ds_dir / "mean_spectra_per_patient.csv", index=False)

    pooled_means, pooled_n = pooled_from_accum(
        accum, len(BIN_SPECS_QUARTILE), n_wavenumbers
    )
    pooled_csv_rows = []
    for quartile_idx in range(len(BIN_SPECS_QUARTILE)):
        row = {"quartile": quartile_idx + 1, "n_sampled": pooled_n[quartile_idx]}
        row.update({wn_cols[k]: float(pooled_means[quartile_idx][k])
                    for k in range(n_wavenumbers)})
        pooled_csv_rows.append(row)
    pd.DataFrame(pooled_csv_rows).to_csv(
        ds_dir / "mean_spectra_pooled.csv", index=False)

    patients_in_grid = sorted({pid for (pid, _) in means.keys()})

    # ---------- mean-spectra figures ----------
    plot_per_patient_spectra_grid(
        means=means, wn=wn, patients=patients_in_grid,
        bin_specs=BIN_SPECS_QUARTILE,
        out_path=ds_dir / f"mean_spectra_by_quartile.{fig_ext}",
        title=f"Stage02 (quartile, {tag}): mean spectrum per patient — Q1..Q4",
        ylabel=f"Mean spectrum ({dataset})",
        kind="raw",
    )
    plot_per_patient_spectra_grid(
        means=means, wn=wn, patients=patients_in_grid,
        bin_specs=BIN_SPECS_QUARTILE,
        out_path=ds_dir / f"quartile_minus_q1.{fig_ext}",
        title=f"Stage02 (quartile, {tag}): (Qk − Q1) per patient",
        ylabel="Mean spectrum (Qk − Q1)",
        kind="diff_vs_first",
    )
    plot_pooled_spectra(
        pooled_means=pooled_means, pooled_n=pooled_n, wn=wn,
        bin_specs=BIN_SPECS_QUARTILE,
        out_path=ds_dir / f"mean_spectra_pooled.{fig_ext}",
        title_left=f"All patients pooled — mean spectrum by quartile ({tag})",
        title_right="Differential signature relative to Q1",
        ylabel_right="Pooled (Qk − Q1)",
    )

    # ---------- spatial envelopes ----------
    if cfg.get("draw_envelope_figures", True):
        env_dir = ds_dir / "od_envelopes_per_patient"
        env_dir.mkdir(exist_ok=True)
        envelope_fmt = str(cfg.get("envelope_format", "pdf")).lower().lstrip(".")
        for patient_id in sorted(patient_maps.keys()):
            core_data = sorted(patient_maps[patient_id], key=lambda t: t[0])
            plot_patient_envelope_grid(
                patient_id=patient_id,
                core_data=core_data,
                bin_fn=bin_fn,
                bin_specs=BIN_SPECS_QUARTILE,
                out_path=env_dir / f"P{patient_id}.{envelope_fmt}",
                title=(f"OD heatmaps + quartile envelopes ({tag}; "
                       f"q25={quartile_cutoffs[0]:.3f}, "
                       f"q50={quartile_cutoffs[1]:.3f}, "
                       f"q75={quartile_cutoffs[2]:.3f})"),
            )

    # ---------- PCA on (patient × quartile) means ----------
    # `view` distinguishes raw amplitude vs per-band z-scored — don't reuse
    # the local `tag` name above.
    pca_summary = {}
    for view, zscore in [("raw", False), ("zscored", True)]:
        pca_result = plot_pca_on_means(
            means=means, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
            out_path=ds_dir / f"pca_on_quartile_means_{view}.{fig_ext}",
            title=f"Stage02 PCA on (patient × quartile) mean spectra — {tag}",
            z_score=zscore,
            draw_trajectories=True,
        )
        pca_summary[view] = pca_result
    pca_summary["quartile_bounds"] = quartile_cutoffs.tolist()
    (ds_dir / "pca_on_quartile_means_summary.json").write_text(
        json.dumps(pca_summary, indent=2)
    )

    # ---------- PCA on pixel cloud (one point = one sampled pixel) ----------
    cloud_summary = {}
    for view, zscore in [("raw", False), ("zscored", True)]:
        pca_result = plot_pca_on_pixel_cloud(
            cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
            out_path=ds_dir / f"pca_on_quartile_cloud_{view}.{fig_ext}",
            title=(f"Stage02 PCA on pixel cloud "
                   f"({cloud_cap} pixels per (patient × quartile), {tag})"),
            z_score=zscore,
        )
        cloud_summary[view] = pca_result
    (ds_dir / "pca_on_quartile_cloud_summary.json").write_text(
        json.dumps(cloud_summary, indent=2)
    )

    # pooled count summary
    print("  Pooled pixel counts per quartile:")
    for q in range(4):
        rng = (f"<{quartile_cutoffs[0]:.3f}" if q == 0
               else f">={quartile_cutoffs[2]:.3f}" if q == 3
               else f"{quartile_cutoffs[q-1]:.3f}-{quartile_cutoffs[q]:.3f}")
        print(f"    Q{q+1} ({rng}):  n={pooled_n[q]:,}")


def main():
    cfg = yaml.safe_load((HERE / "config.yaml").read_text())
    out_root = (HERE / cfg["output_dir"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ds_factors = list(cfg.get("ds_factors", [4]))

    dataset = cfg.get("dataset", DEFAULT_DATASET)
    manifest = load_manifest(dataset)
    wn = load_wavenumbers(dataset)
    dataset_spec = get_dataset(dataset)
    print(f"Dataset:  {dataset}  →  {dataset_spec.manifest}")
    print(f"Manifest: {len(manifest)} cores, "
          f"n_wavenumbers={wn.size} "
          f"({wn.min():.0f}-{wn.max():.0f} cm^-1)")
    print(f"ds_factors: {ds_factors}")

    for ds in ds_factors:
        ds_name = "raw" if ds == 1 else f"ds{ds}"
        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==== Stage 02 @ ds={ds}  ->  {ds_dir} ====")
        run_one_ds(cfg, ds, ds_dir, manifest, wn, dataset)

    print("\nStage02 done.")


if __name__ == "__main__":
    main()
