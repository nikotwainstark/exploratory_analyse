"""Stage 02 — interactive / Spyder version.

Run cell-by-cell with Ctrl+Enter (every `# %%` line starts a new cell).
Edit `ds` in the setup cell to switch resolution; all later cells use that ds.
All intermediate variables (`quartile_cutoffs`, `accum`, `means`, `clouds`,
...) stay as module globals so you can inspect them in the Variable Explorer.

For batch / CLI use, run `python run.py` instead.

**Spyder users**: before running the first cell, set the Working Directory
to *this file's folder* (Tools → Preferences → Working Directory, or click
the folder icon next to the path bar).  Otherwise `__file__` is undefined
when running cell-by-cell and the script can't find `_lib/`.
"""

# %% [setup] — imports, paths, target ds
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import yaml

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    # Spyder cell-by-cell mode: __file__ is undefined.
    HERE = Path.cwd().resolve()
    if not (HERE / "config.yaml").is_file():
        raise RuntimeError(
            "Could not locate stage folder. In Spyder, set the Working "
            "Directory to the folder containing this script's config.yaml "
            f"(currently cwd={HERE})."
        )
sys.path.insert(0, str(HERE.parent))

from _lib import constants as C
from _lib.datasets import DEFAULT_DATASET
from _lib.io import load_manifest, load_wavenumbers, iter_cores, load_core_triplet
from _lib.aggregation import (
    accumulate_per_patient_spectra_stratified,
    pooled_from_accum,
)
from _lib.plotting import (
    plot_patient_envelope_grid, plot_per_patient_spectra_grid,
    plot_pooled_spectra, plot_pca_on_means, plot_pca_on_pixel_cloud,
)

# Reuse the helpers + constants from run.py
from run import BIN_SPECS_QUARTILE, make_quartile_bin_fn, pass1_collect_od

cfg = yaml.safe_load((HERE / "config.yaml").read_text())

# ───────────── EDIT THIS to switch resolution ─────────────
ds = 4                                                # 1, 2, 4, or 8
# ───────────────────────────────────────────────────────────

ds_dir = (HERE / cfg["output_dir"] / ("raw" if ds == 1 else f"ds{ds}")).resolve()
ds_dir.mkdir(parents=True, exist_ok=True)
fig_ext = "pdf" if cfg.get("vector_figures", True) else "png"

dataset = cfg.get("dataset", DEFAULT_DATASET)
manifest = load_manifest(dataset)
wn = load_wavenumbers(dataset)
n_wavenumbers = wn.size
tag = f"{dataset} + ds={ds}"
print(f"dataset={dataset}, ds={ds}, n_wavenumbers={n_wavenumbers}, "
      f"manifest cores={len(manifest)}, ds_dir={ds_dir}")


# %% [phase 1] — global OD quartile cutoffs at this ds
od_all = pass1_collect_od(manifest, ds)
quartile_cutoffs = np.percentile(od_all, [25, 50, 75])
print(f"cutoffs (n={od_all.size:,}): "
      f"q25={quartile_cutoffs[0]:.4f}  "
      f"q50={quartile_cutoffs[1]:.4f}  "
      f"q75={quartile_cutoffs[2]:.4f}")


# %% [phase 2] — stratified-by-core accumulator + cached OD/epi maps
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
means = {key: cell["sum"] / max(cell["n_sampled"], 1)
         for key, cell in accum.items()}
clouds = {key: cell["cloud"] for key, cell in accum.items()}
patients_in_grid = sorted({pid for (pid, _) in means.keys()})
print(f"accum cells: {len(accum)}; patients in grid: {len(patients_in_grid)}")


# %% [phase 3] — per-patient mean-spectra grid (raw + diff) + pooled view
plot_per_patient_spectra_grid(
    means=means, wn=wn, patients=patients_in_grid, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"mean_spectra_by_quartile.{fig_ext}",
    title=f"Stage02 (quartile, {tag}): mean spectrum per patient — Q1..Q4",
    ylabel=f"Mean spectrum ({dataset})", kind="raw",
)
plot_per_patient_spectra_grid(
    means=means, wn=wn, patients=patients_in_grid, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"quartile_minus_q1.{fig_ext}",
    title=f"Stage02 (quartile, {tag}): (Qk − Q1) per patient",
    ylabel="Mean spectrum (Qk − Q1)", kind="diff_vs_first",
)
pooled_means, pooled_n = pooled_from_accum(
    accum, len(BIN_SPECS_QUARTILE), n_wavenumbers
)
plot_pooled_spectra(
    pooled_means=pooled_means, pooled_n=pooled_n, wn=wn,
    bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"mean_spectra_pooled.{fig_ext}",
    title_left=f"Pooled mean spectrum by quartile ({tag})",
    title_right="Differential signature relative to Q1",
    ylabel_right="Pooled (Qk − Q1)",
)


# %% [phase 4] — spatial envelopes (per patient, Q1..Q4 filled colours)
env_dir = ds_dir / "od_envelopes_per_patient"
env_dir.mkdir(exist_ok=True)
for patient_id in sorted(patient_maps.keys()):
    core_data = sorted(patient_maps[patient_id], key=lambda t: t[0])
    plot_patient_envelope_grid(
        patient_id=patient_id, core_data=core_data,
        bin_fn=bin_fn, bin_specs=BIN_SPECS_QUARTILE,
        out_path=env_dir / f"P{patient_id}.pdf",
        title=(f"OD heatmaps + quartile envelopes ({tag}; "
               f"q25={quartile_cutoffs[0]:.3f}, "
               f"q50={quartile_cutoffs[1]:.3f}, "
               f"q75={quartile_cutoffs[2]:.3f})"),
    )


# %% [phase 5] — PCA on (patient × quartile) means (raw + z-scored, Q1→Q4 trajectory)
pca_result_means_raw = plot_pca_on_means(
    means=means, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"pca_on_quartile_means_raw.{fig_ext}",
    title=f"Stage02 PCA on (patient × quartile) means — {tag}",
    z_score=False, draw_trajectories=True,
)
pca_result_means_z = plot_pca_on_means(
    means=means, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"pca_on_quartile_means_zscored.{fig_ext}",
    title=f"Stage02 PCA on (patient × quartile) means — {tag}",
    z_score=True, draw_trajectories=True,
)
print("means PCA raw  :", pca_result_means_raw)
print("means PCA zscr :", pca_result_means_z)


# %% [phase 6] — PCA on pixel cloud (raw + z-scored) with 95% ellipse per quartile
pca_result_cloud_raw = plot_pca_on_pixel_cloud(
    cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"pca_on_quartile_cloud_raw.{fig_ext}",
    title=f"Stage02 PCA on pixel cloud — {tag}",
    z_score=False,
)
pca_result_cloud_z = plot_pca_on_pixel_cloud(
    cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_QUARTILE,
    out_path=ds_dir / f"pca_on_quartile_cloud_zscored.{fig_ext}",
    title=f"Stage02 PCA on pixel cloud — {tag}",
    z_score=True,
)
print("cloud PCA raw  :", pca_result_cloud_raw)
print("cloud PCA zscr :", pca_result_cloud_z)
