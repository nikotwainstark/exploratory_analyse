"""Stage 03 — within-core paired spectral signature (L1).  Interactive version.

Run cell-by-cell with Ctrl+Enter (every `# %%` line starts a new cell).
Edit `ds` in the setup cell to switch resolution; all later cells use that ds.
Intermediate variables (`trackA`, `trackB`, `trackA_long`, `trackB_long`, ...)
stay as module globals for the Variable Explorer.

Stage 03 works **inside each core** — patient, FFPE block, IHC batch and
scanner session are all held fixed. Two tracks per core:

  Track A — binary paired contrast: per-band Cohen d between
            high (OD >= 0.25) and neg (OD < 0.05) pixels, eligible cores only.
  Track B — continuous: per-band Spearman rho between spectrum and OD,
            using every valid epithelial pixel of the core.

All the analysis logic lives in `run.py`; this file just calls it cell by
cell. For batch / CLI use run `python run.py [--config xx.yaml]` instead.

**Spyder users**: set the Working Directory to this file's folder before
running the first cell, otherwise `__file__` is undefined and `_lib/` is not
found.
"""

# %% [setup] — imports, paths, target ds
from pathlib import Path
import sys
import yaml

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd().resolve()
    if not (HERE / "config.yaml").is_file():
        raise RuntimeError(
            "Could not locate stage folder. In Spyder / the VS Code "
            "Interactive Window, set the Working Directory to the folder "
            f"containing this script's config.yaml (currently cwd={HERE})."
        )
sys.path.insert(0, str(HERE.parent))

from _lib import constants as C
from _lib.datasets import DEFAULT_DATASET
from _lib.io import load_manifest, load_wavenumbers, iter_cores

# All helpers + plotters come from run.py — single source of truth.
from run import (
    compute_per_core_effects, build_long_tables, pick_representative_cores,
    plot_per_band_consistency, plot_reference_band_forest,
    plot_representative_cores,
)

cfg = yaml.safe_load((HERE / "config.yaml").read_text())

# ───────────── EDIT THIS to switch resolution ─────────────
ds = 4                                                # 4 (headline) or 8
# ───────────────────────────────────────────────────────────

ds_dir = (HERE / cfg["output_dir"] / ("raw" if ds == 1 else f"ds{ds}")).resolve()
ds_dir.mkdir(parents=True, exist_ok=True)
fig_ext = "pdf" if cfg.get("vector_figures", True) else "png"

dataset = cfg.get("dataset", DEFAULT_DATASET)
manifest = load_manifest(dataset)
wn = load_wavenumbers(dataset)
tag = f"{dataset} + ds={ds}"

min_per_class = int(cfg.get("min_pixels_per_class", 20))
min_trackB = int(cfg.get("min_pixels_trackB", 50))

# Track A OD caps: null (~) in config => protocol defaults from constants.py.
_neg, _high = cfg.get("od_neg_cap"), cfg.get("od_high_floor")
neg_cap = C.OD_NEG_HI if _neg is None else float(_neg)
high_floor = C.OD_HIGH_LO if _high is None else float(_high)

print(f"dataset={dataset}, ds={ds}, n_wavenumbers={wn.size}, "
      f"manifest cores={len(manifest)}, ds_dir={ds_dir}")
print(f"Track A: OD caps neg<{neg_cap}, high>={high_floor}; "
      f">= {min_per_class} px in BOTH classes; Track B: >= {min_trackB} valid px")


# %% [phase 1] — stream cores: per-core Track A + Track B effects
trackA, trackB, skipped = compute_per_core_effects(
    manifest, ds, wn.size, min_per_class, min_trackB, neg_cap, high_floor
)
n_patients_A = len({v["patient_id"] for v in trackA.values()})
n_patients_B = len({v["patient_id"] for v in trackB.values()})
print(f"Track A: {len(trackA)} eligible cores / {n_patients_A} patients")
print(f"Track B: {len(trackB)} cores / {n_patients_B} patients")
print(f"skipped: load_fail={len(skipped['load_fail'])}, "
      f"trackA_ineligible={len(skipped['trackA_ineligible'])}, "
      f"trackB_too_few={len(skipped['trackB_too_few'])}")


# %% [phase 2] — assemble long-format tables + save CSVs
trackA_long, trackB_long = build_long_tables(trackA, trackB, wn)
trackA_long.to_csv(ds_dir / "per_core_trackA_effects.csv", index=False)
trackB_long.to_csv(ds_dir / "per_core_trackB_spearman.csv", index=False)
print(f"wrote per_core_trackA_effects.csv ({len(trackA_long)} rows), "
      f"per_core_trackB_spearman.csv ({len(trackB_long)} rows)")


# %% [phase 3] — per-band consistency across cores (median + IQR)
plot_per_band_consistency(
    trackA_long, trackB_long,
    ds_dir / f"per_band_consistency.{fig_ext}", tag,
)
print(f"wrote per_band_consistency.{fig_ext}")


# %% [phase 4] — forest plot: per-core effect averaged over each annotated band
plot_reference_band_forest(
    trackA_long, trackB_long,
    ds_dir / f"reference_band_forest.{fig_ext}", tag,
)
print(f"wrote reference_band_forest.{fig_ext}")


# %% [phase 5] — representative core panels (OD map | class masks | high−neg diff)
rep = pick_representative_cores(trackA, cfg)
rec_by_id = {rec.core_id: rec
             for rec in iter_cores(manifest, include_excluded=False)}
plot_representative_cores(
    rep, trackA, rec_by_id, ds, wn,
    ds_dir / f"representative_cores.{fig_ext}", tag,
)
print(f"representative cores: {rep}")
