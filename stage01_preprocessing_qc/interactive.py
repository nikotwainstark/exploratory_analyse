"""Stage 01 — interactive / Spyder version.

Run cell-by-cell with Ctrl+Enter (every `# %%` line starts a new cell).
Edit `ds` in the setup cell to switch resolution; all later cells use that ds.
All intermediate variables (`summary`, `accum`, `means`, `clouds`, ...) stay
as module globals so you can inspect them in the Variable Explorer.

For batch / CLI use, run `python run.py` instead — same logic, all ds factors,
no module-level state.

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
from _lib.io import (
    load_manifest, load_wavenumbers, iter_cores, load_core_triplet,
)
from _lib.aggregation import (
    accumulate_per_patient_spectra_stratified,
    pooled_from_accum,
)
from _lib.plotting import (
    plot_patient_envelope_grid, plot_per_patient_spectra_grid,
    plot_pooled_spectra, plot_pca_on_means, plot_pca_on_pixel_cloud,
)

# Reuse the helpers + constants from run.py (no duplication)
from run import BIN_SPECS_BINARY, binary_bin_fn, _per_core_stats

cfg = yaml.safe_load((HERE / "config.yaml").read_text())

# ───────────── EDIT THIS to switch resolution ─────────────
ds = 4                                                # 1, 2, 4, or 8
# ───────────────────────────────────────────────────────────

ds_dir = (HERE / cfg["output_dir"] / ("raw" if ds == 1 else f"ds{ds}")).resolve()
ds_dir.mkdir(parents=True, exist_ok=True)
fig_ext = "pdf" if cfg.get("vector_summary_figures", True) else "png"

dataset = cfg.get("dataset", DEFAULT_DATASET)
manifest = load_manifest(dataset)
wn = load_wavenumbers(dataset)
n_wavenumbers = wn.size
tag = f"{dataset} + ds={ds}"
print(f"dataset={dataset}, ds={ds}, n_wavenumbers={n_wavenumbers}, "
      f"manifest cores={len(manifest)}, ds_dir={ds_dir}")


# %% [phase 1] — per-core stats + OD pool + envelope cache (one disk pass)
per_core_rows: list[dict] = []
od_all_pixels: list[np.ndarray] = []
per_patient_cores: dict[int, list] = {}
missing_or_bad: list[str] = []
min_epi = int(cfg["min_epi_pixels_warn"])

for rec in iter_cores(manifest, include_excluded=False):
    triplet = load_core_triplet(rec, downsample_factor=ds)
    if triplet is None:
        missing_or_bad.append(rec.core_id); continue
    hs, epi, od = triplet
    core_stats = _per_core_stats(hs, epi, od)
    core_stats.update(CORE_ID=rec.core_id, PATIENT_ID=rec.patient_id)
    per_core_rows.append(core_stats)
    valid = epi & np.isfinite(od)
    if valid.any():
        od_all_pixels.append(od[valid].astype(np.float32))
    per_patient_cores.setdefault(rec.patient_id, []).append(
        (rec.core_id, od.copy(), epi.copy())
    )

summary = (pd.DataFrame(per_core_rows)
           .sort_values(["PATIENT_ID", "CORE_ID"])
           .reset_index(drop=True))
patient_summary = summary.groupby("PATIENT_ID").agg(
    n_cores=("CORE_ID", "nunique"), n_epi=("n_epi", "sum"),
    n_high=("n_high", "sum"), n_neg=("n_neg", "sum"),
).reset_index()
patient_summary["has_both_classes"] = (
    (patient_summary["n_high"] > 0) & (patient_summary["n_neg"] > 0)
)
print(f"kept {len(summary)} cores / {patient_summary.PATIENT_ID.nunique()} patients; "
      f"Track A eligible = {int(patient_summary['has_both_classes'].sum())}")


# %% [phase 2] — stratified-by-core spectra accumulator (the long step)
sample_cap = cfg.get("sample_pixels_per_bin", 5000)
cloud_cap = cfg.get("pca_cloud_pixels_per_bin", 200)
accum, _ = accumulate_per_patient_spectra_stratified(
    manifest=manifest,
    bin_fn=binary_bin_fn,
    n_bins=len(BIN_SPECS_BINARY),
    n_wavenumbers=n_wavenumbers,
    cache_maps=False,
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
    means=means, wn=wn, patients=patients_in_grid, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"mean_spectra_by_class.{fig_ext}",
    title=f"Stage01 (binary, {tag}): mean spectrum per patient",
    ylabel=f"Mean spectrum ({dataset})", kind="raw",
)
plot_per_patient_spectra_grid(
    means=means, wn=wn, patients=patients_in_grid, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"diff_high_minus_neg.{fig_ext}",
    title=f"Stage01 (binary, {tag}): high − neg per patient",
    ylabel="Mean spectrum (high − neg)", kind="diff_vs_first",
)
pooled_means, pooled_n = pooled_from_accum(
    accum, len(BIN_SPECS_BINARY), n_wavenumbers
)
plot_pooled_spectra(
    pooled_means=pooled_means, pooled_n=pooled_n, wn=wn,
    bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"mean_spectra_pooled_binary.{fig_ext}",
    title_left=f"Pooled mean spectrum by class ({tag})",
    title_right="Pooled (high − neg)",
    ylabel_right="Pooled (high − neg)",
)


# %% [phase 4] — spatial envelopes (per patient)
env_dir = ds_dir / "od_envelopes_per_patient"
env_dir.mkdir(exist_ok=True)
sensitivity_levels = cfg.get("sensitivity_iso_levels", [0.15, 0.20, 0.30])
for patient_id in sorted(per_patient_cores.keys()):
    core_data = sorted(per_patient_cores[patient_id], key=lambda t: t[0])
    plot_patient_envelope_grid(
        patient_id=patient_id, core_data=core_data,
        bin_fn=binary_bin_fn, bin_specs=BIN_SPECS_BINARY,
        out_path=env_dir / f"P{patient_id}.pdf",
        title=f"OD heatmaps + Track A envelopes ({tag})",
        legend_extra=f"gray dashed: {sensitivity_levels} (sensitivity grid)",
        sensitivity_levels=sensitivity_levels,
    )


# %% [phase 5] — PCA on (patient × class) means  (raw + z-scored)
pca_result_means_raw = plot_pca_on_means(
    means=means, wn=wn, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"pca_on_class_means_raw.{fig_ext}",
    title=f"Stage01 PCA on (patient × class) means — {tag}",
    z_score=False, draw_trajectories=False,
)
pca_result_means_z = plot_pca_on_means(
    means=means, wn=wn, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"pca_on_class_means_zscored.{fig_ext}",
    title=f"Stage01 PCA on (patient × class) means — {tag}",
    z_score=True, draw_trajectories=False,
)
print("means PCA raw  :", pca_result_means_raw)
print("means PCA zscr :", pca_result_means_z)


# %% [phase 6] — PCA on pixel cloud  (raw + z-scored) with 95% ellipse per bin
pca_result_cloud_raw = plot_pca_on_pixel_cloud(
    cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"pca_on_class_cloud_raw.{fig_ext}",
    title=f"Stage01 PCA on pixel cloud — {tag}",
    z_score=False,
)
pca_result_cloud_z = plot_pca_on_pixel_cloud(
    cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_BINARY,
    out_path=ds_dir / f"pca_on_class_cloud_zscored.{fig_ext}",
    title=f"Stage01 PCA on pixel cloud — {tag}",
    z_score=True,
)
print("cloud PCA raw  :", pca_result_cloud_raw)
print("cloud PCA zscr :", pca_result_cloud_z)
