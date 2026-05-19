"""Stage 03 — within-core paired spectral signature (L1, Track A + B). Batch entry.

Usage
-----
    python run.py                          # uses ./config.yaml
    python run.py --config my_config.yaml  # custom config
    python run.py -c my_config.yaml        # short form

Loops every ds in `config.yaml::ds_factors` and, for each, produces under
`outputs/<ds_subdir>/`:

    per_core_trackA_effects.csv    per (core × band) Cohen d, high−neg diff
    per_core_trackB_spearman.csv   per (core × band) Spearman ρ vs OD
    per_band_consistency.<ext>     per-band median ± IQR across cores
    reference_band_forest.<ext>    per-core effect averaged over each annotated band
    representative_cores.<ext>     class masks · mean spectra+diff · class PCA

Stage 03 works inside each core — patient, FFPE block, IHC batch and scanner
session are all held fixed. `interactive.py` imports the helpers below for
cell-by-cell exploration.
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import constants as C  # noqa: E402
from _lib.datasets import DEFAULT_DATASET, get_dataset  # noqa: E402
from _lib.io import (  # noqa: E402
    load_manifest, load_wavenumbers, iter_cores, load_core_triplet,
)
from _lib.plotting import _insert_gaps, _annotate_bands  # noqa: E402


HERE = Path(__file__).resolve().parent


# ===========================================================================
# Per-band effect-size helpers
# ===========================================================================

def valid_pixel_mask(hs: np.ndarray, epi: np.ndarray, od: np.ndarray) -> np.ndarray:
    """Project-wide valid-pixel rule: epithelial, finite OD, non-zero spectrum."""
    return epi & np.isfinite(od) & np.any(hs != 0, axis=2)


def cohen_d_per_band(high: np.ndarray, neg: np.ndarray) -> np.ndarray:
    """Per-band Cohen d = (mean_high − mean_neg) / pooled_sd.  Positive => the
    band is higher in high-OD pixels.  `high`/`neg` are (n, K) pixel matrices."""
    n1, n2 = high.shape[0], neg.shape[0]
    v1, v2 = high.var(axis=0, ddof=1), neg.var(axis=0, ddof=1)
    pooled_sd = np.sqrt(((n1 - 1) * v1 + (n2 - 1) * v2) / (n1 + n2 - 2))
    diff = high.mean(axis=0) - neg.mean(axis=0)
    return np.where(pooled_sd > 0, diff / pooled_sd, np.nan)


def spearman_per_band(X: np.ndarray, od: np.ndarray) -> np.ndarray:
    """Per-band Spearman ρ between each band's value and pixel OD.
    `X` is (n, K), `od` is (n,).  Spearman = Pearson on ranks."""
    rank_od = rankdata(od)
    rank_od = rank_od - rank_od.mean()
    denom_od = np.sqrt((rank_od ** 2).sum())
    K = X.shape[1]
    rho = np.empty(K)
    for k in range(K):
        rk = rankdata(X[:, k])
        rk = rk - rk.mean()
        denom_k = np.sqrt((rk ** 2).sum())
        rho[k] = ((rk @ rank_od) / (denom_k * denom_od)
                  if denom_k > 0 and denom_od > 0 else np.nan)
    return rho


def pca_2d(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-band z-score `X` (n, K), then PCA via SVD.  Returns the first two
    PC scores (n, 2) and their explained-variance ratios (2,).  Zero-variance
    bands are left at z = 0 so they contribute nothing."""
    sd = X.std(axis=0)
    Xz = (X - X.mean(axis=0)) / np.where(sd > 0, sd, 1.0)
    Xc = Xz - Xz.mean(axis=0)
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    scores = Xc @ Vt[:2].T
    var_ratio = S ** 2 / (S ** 2).sum()
    return scores, var_ratio[:2]


# ===========================================================================
# Per-core streaming + table assembly
# ===========================================================================

def compute_per_core_effects(
    manifest: pd.DataFrame, ds: int, n_wavenumbers: int,
    min_per_class: int, min_trackB: int,
    neg_cap: float = C.OD_NEG_HI, high_floor: float = C.OD_HIGH_LO,
) -> tuple[dict, dict, dict]:
    """Stream every core once; compute Track A (eligible cores) + Track B.

    Returns (trackA, trackB, skipped). Spectra are processed then dropped —
    only small per-band result arrays are retained.
    """
    trackA: dict[str, dict] = {}
    trackB: dict[str, dict] = {}
    skipped = {"load_fail": [], "trackA_ineligible": [], "trackB_too_few": []}

    for rec in iter_cores(manifest, include_excluded=False):
        triplet = load_core_triplet(rec, downsample_factor=ds)
        if triplet is None:
            skipped["load_fail"].append(rec.core_id)
            continue
        hs, epi, od = triplet
        valid = valid_pixel_mask(hs, epi, od)
        n_valid = int(valid.sum())
        if n_valid == 0:
            skipped["trackB_too_few"].append(rec.core_id)
            continue

        spectra = hs[valid].astype(np.float32)        # (n_valid, K)
        od_valid = od[valid].astype(np.float64)

        # ---- Track B: continuous within-core OD ----
        if n_valid >= min_trackB:
            trackB[rec.core_id] = dict(
                patient_id=rec.patient_id, n_valid=n_valid,
                spearman=spearman_per_band(spectra, od_valid),
            )
        else:
            skipped["trackB_too_few"].append(rec.core_id)

        # ---- Track A: binary paired contrast ----
        neg_mask = od_valid < neg_cap
        high_mask = od_valid >= high_floor
        n_neg, n_high = int(neg_mask.sum()), int(high_mask.sum())
        if n_neg >= min_per_class and n_high >= min_per_class:
            high_px, neg_px = spectra[high_mask], spectra[neg_mask]
            trackA[rec.core_id] = dict(
                patient_id=rec.patient_id, n_high=n_high, n_neg=n_neg,
                mean_high=high_px.mean(axis=0), mean_neg=neg_px.mean(axis=0),
                cohen_d=cohen_d_per_band(high_px, neg_px),
            )
        else:
            skipped["trackA_ineligible"].append(rec.core_id)

    return trackA, trackB, skipped


def build_long_tables(
    trackA: dict, trackB: dict, wn: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse the per-core dicts into long-format (core × band) DataFrames."""
    n_wavenumbers = wn.size
    a_rows = []
    for core_id, r in sorted(trackA.items()):
        for k in range(n_wavenumbers):
            a_rows.append(dict(
                PATIENT_ID=r["patient_id"], CORE_ID=core_id,
                wavenumber=float(wn[k]), n_high=r["n_high"], n_neg=r["n_neg"],
                cohen_d=float(r["cohen_d"][k]),
                high_minus_neg=float(r["mean_high"][k] - r["mean_neg"][k]),
            ))
    b_rows = []
    for core_id, r in sorted(trackB.items()):
        for k in range(n_wavenumbers):
            b_rows.append(dict(
                PATIENT_ID=r["patient_id"], CORE_ID=core_id,
                wavenumber=float(wn[k]), n_valid=r["n_valid"],
                spearman_rho=float(r["spearman"][k]),
            ))
    return pd.DataFrame(a_rows), pd.DataFrame(b_rows)


def pick_representative_cores(trackA: dict, cfg: dict) -> list[str]:
    """Config-listed cores, or auto-pick the eligible cores with the most
    paired pixels."""
    rep = list(cfg.get("representative_cores", []))
    if rep:
        return [c for c in rep if c in trackA]
    ranked = sorted(trackA.items(),
                    key=lambda kv: min(kv[1]["n_high"], kv[1]["n_neg"]),
                    reverse=True)
    return [core_id for core_id, _ in ranked[: int(cfg.get("n_representative", 3))]]


# ===========================================================================
# Plotting
# ===========================================================================

def _band_summary(long_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    """Per-band median + IQR across cores."""
    g = long_df.groupby("wavenumber")[value_col]
    return pd.DataFrame({
        "wavenumber": g.median().index,
        "median": g.median().values,
        "q25": g.quantile(0.25).values,
        "q75": g.quantile(0.75).values,
    }).sort_values("wavenumber").reset_index(drop=True)


def plot_per_band_consistency(trackA_long, trackB_long, out_path, tag):
    """2-panel per-band median ± IQR across cores: Cohen d, Spearman ρ."""
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    panels = [
        (axes[0], trackA_long, "cohen_d", "Cohen d (high − neg)", 0.0, "tab:red"),
        (axes[1], trackB_long, "spearman_rho", "Spearman ρ (band vs OD)", 0.0, "tab:blue"),
    ]
    for ax, long_df, col, ylabel, ref, color in panels:
        if long_df.empty:
            ax.text(0.5, 0.5, "no cores", transform=ax.transAxes, ha="center")
            ax.set_ylabel(ylabel)
            continue
        s = _band_summary(long_df, col)
        wn_g, med_g = _insert_gaps(s["wavenumber"].values, s["median"].values)
        _, q25_g = _insert_gaps(s["wavenumber"].values, s["q25"].values)
        _, q75_g = _insert_gaps(s["wavenumber"].values, s["q75"].values)
        ax.fill_between(wn_g, q25_g, q75_g, color=color, alpha=0.2,
                        label="IQR across cores")
        ax.plot(wn_g, med_g, color=color, lw=1.4, label="median across cores")
        _annotate_bands(ax)
        ax.axhline(ref, color="black", lw=0.5, alpha=0.4)
        ax.invert_xaxis()
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    axes[-1].set_xlabel("Wavenumber (cm$^{-1}$)")
    fig.suptitle(f"Stage03 within-core per-band consistency — {tag}", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_reference_band_forest(trackA_long, trackB_long, out_path, tag):
    """Per-core effect averaged over each annotated band range — strip + median.

    For every band in `constants.BAND_ANNOTATIONS`, each core's effect is the
    mean of the per-band values over all channels whose wavenumber falls in
    [lo, hi]. One dot per core; the black `|` marks the across-core median."""
    bands = C.BAND_ANNOTATIONS
    fig, axes = plt.subplots(1, 2, figsize=(12, max(5, 0.85 * len(bands))))
    specs = [
        (axes[0], trackA_long, "cohen_d", "Cohen d (high − neg)", 0.0, "tab:red"),
        (axes[1], trackB_long, "spearman_rho", "Spearman ρ (band vs OD)", 0.0, "tab:blue"),
    ]
    for ax, long_df, col, xlabel, ref, color in specs:
        if long_df.empty:
            ax.text(0.5, 0.5, "no cores", transform=ax.transAxes, ha="center")
            ax.set_xlabel(xlabel)
            continue
        ypos = np.arange(len(bands))
        for i, (lo, hi, _name, _c) in enumerate(bands):
            sub = long_df[(long_df["wavenumber"] >= lo)
                          & (long_df["wavenumber"] <= hi)]
            if sub.empty:
                continue
            vals = sub.groupby("CORE_ID")[col].mean().dropna().values
            if len(vals) == 0:
                continue
            jitter = (np.random.default_rng(C.RNG_SEED + i).random(len(vals)) - 0.5) * 0.5
            ax.scatter(vals, ypos[i] + jitter, s=10, alpha=0.35,
                       color=color, edgecolors="none")
            ax.scatter(np.median(vals), ypos[i], s=120, color="black",
                       marker="|", zorder=3)
        ax.axvline(ref, color="black", lw=0.6, alpha=0.5)
        ax.set_yticks(ypos)
        ax.set_yticklabels([f"{name}\n({lo:.0f}-{hi:.0f})"
                            for lo, hi, name, _c in bands])
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3, axis="x")
        ax.set_title(f"per-core band-mean effect  (black | = median, "
                     f"n={long_df['CORE_ID'].nunique()} cores)")
    fig.suptitle(f"Stage03 reference-band forest — {tag}", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_representative_cores(rep_core_ids, trackA, rec_by_id, ds, wn,
                              out_path, tag,
                              neg_cap=C.OD_NEG_HI, high_floor=C.OD_HIGH_LO,
                              pca_sample=200):
    """For each representative core, three panels:
      1. OD heatmap with neg (blue) / high (red) class fills.
      2. mean high (red) + mean neg (blue) spectra, with the high−neg
         difference on a separate right-hand axis (so it stays readable).
      3. PCA of `pca_sample` pixels per class (per-band z-scored), PC1 vs PC2.
    """
    n_rep = len(rep_core_ids)
    if n_rep == 0:
        return
    fig, axes = plt.subplots(n_rep, 3, figsize=(15, 3.8 * n_rep), squeeze=False)
    for i, core_id in enumerate(rep_core_ids):
        rec = rec_by_id.get(core_id)
        r = trackA.get(core_id)
        if rec is None or r is None:
            for j in range(3):
                axes[i][j].axis("off")
            continue
        hs, epi, od = load_core_triplet(rec, downsample_factor=ds)
        valid = valid_pixel_mask(hs, epi, od)
        od_disp = np.where(valid, od, np.nan)
        vmax = max(0.3, float(np.nanpercentile(od_disp, 99)))

        # ---- panel 1: OD heatmap + neg/high class fills ----
        ax = axes[i][0]
        ax.imshow(od_disp, cmap="gray", vmin=-0.05, vmax=vmax)
        overlay = np.zeros((*od.shape, 4), dtype=np.float32)
        overlay[valid & (od < neg_cap)] = (0, 0, 1, 0.55)            # neg blue
        overlay[valid & (od >= high_floor)] = (1, 0, 0, 0.55)        # high red
        ax.imshow(overlay)
        ax.set_title(f"{core_id} (P{rec.patient_id})  "
                     f"neg={r['n_neg']} (blue)  high={r['n_high']} (red)",
                     fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])

        # ---- panel 2: mean spectra (left axis) + high−neg diff (right axis) --
        ax = axes[i][1]
        wn_g, mh_g = _insert_gaps(wn, r["mean_high"])
        _, mn_g = _insert_gaps(wn, r["mean_neg"])
        _, diff_g = _insert_gaps(wn, r["mean_high"] - r["mean_neg"])
        l_hi, = ax.plot(wn_g, mh_g, color="tab:red", lw=1.0, label="mean high")
        l_ng, = ax.plot(wn_g, mn_g, color="tab:blue", lw=1.0, label="mean neg")
        _annotate_bands(ax)
        ax.axhline(0, color="black", lw=0.5, alpha=0.4)
        ax.invert_xaxis()
        ax.set_xlabel("Wavenumber (cm$^{-1}$)")
        ax.set_ylabel("mean 2nd-deriv (SNV)")
        ax.grid(alpha=0.3)
        ax2 = ax.twinx()                       # diff on its own scale
        l_df, = ax2.plot(wn_g, diff_g, color="black", lw=1.2, label="high − neg")
        ax2.set_ylabel("high − neg")
        ax.legend([l_hi, l_ng, l_df], ["mean high", "mean neg", "high − neg"],
                  fontsize=7, loc="best")
        ax.set_title("class mean spectra + difference", fontsize=9)

        # ---- panel 3: PCA of sampled pixels, per-band z-scored ----
        ax = axes[i][2]
        spectra = hs[valid].astype(np.float64)
        od_v = od[valid]
        high_px = spectra[od_v >= high_floor]
        neg_px = spectra[od_v < neg_cap]
        rng = np.random.default_rng(C.RNG_SEED + i)

        def _samp(x, n=pca_sample):
            return x if len(x) <= n else x[rng.choice(len(x), n, replace=False)]

        h_s, n_s = _samp(high_px), _samp(neg_px)
        scores, vr = pca_2d(np.vstack([h_s, n_s]))
        nh = len(h_s)
        ax.scatter(scores[nh:, 0], scores[nh:, 1], s=9, c="tab:blue",
                   alpha=0.5, edgecolors="none", label=f"neg (n={len(n_s)})")
        ax.scatter(scores[:nh, 0], scores[:nh, 1], s=9, c="tab:red",
                   alpha=0.5, edgecolors="none", label=f"high (n={nh})")
        ax.axhline(0, color="black", lw=0.4, alpha=0.3)
        ax.axvline(0, color="black", lw=0.4, alpha=0.3)
        ax.set_xlabel(f"PC1 ({vr[0] * 100:.0f}%)")
        ax.set_ylabel(f"PC2 ({vr[1] * 100:.0f}%)")
        ax.set_title("PCA (per-band z-scored pixels)", fontsize=9)
        ax.legend(fontsize=7, loc="best")
        ax.grid(alpha=0.3)
    fig.suptitle(f"Stage03 representative cores — {tag}", fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# ===========================================================================
# Per-ds driver + CLI
# ===========================================================================

def run_one_ds(cfg: dict, ds: int, ds_dir: Path, manifest: pd.DataFrame,
               wn: np.ndarray, dataset: str) -> None:
    """Produce the full Stage-03 output set at one ds factor."""
    fig_ext = "pdf" if cfg.get("vector_figures", True) else "png"
    tag = f"{dataset} + ds={ds}"
    min_per_class = int(cfg.get("min_pixels_per_class", 20))
    min_trackB = int(cfg.get("min_pixels_trackB", 50))

    # Track A OD caps: fall through to constants.py unless the config
    # overrides them (key absent or null => default).
    _neg = cfg.get("od_neg_cap")
    _high = cfg.get("od_high_floor")
    neg_cap = C.OD_NEG_HI if _neg is None else float(_neg)
    high_floor = C.OD_HIGH_LO if _high is None else float(_high)
    print(f"  Track A OD caps: neg < {neg_cap}, high >= {high_floor}")

    trackA, trackB, skipped = compute_per_core_effects(
        manifest, ds, wn.size, min_per_class, min_trackB, neg_cap, high_floor
    )
    n_pat_A = len({v["patient_id"] for v in trackA.values()})
    n_pat_B = len({v["patient_id"] for v in trackB.values()})
    print(f"  Track A: {len(trackA)} eligible cores / {n_pat_A} patients")
    print(f"  Track B: {len(trackB)} cores / {n_pat_B} patients")
    print(f"  skipped: load_fail={len(skipped['load_fail'])}, "
          f"trackA_ineligible={len(skipped['trackA_ineligible'])}, "
          f"trackB_too_few={len(skipped['trackB_too_few'])}")

    trackA_long, trackB_long = build_long_tables(trackA, trackB, wn)
    trackA_long.to_csv(ds_dir / "per_core_trackA_effects.csv", index=False)
    trackB_long.to_csv(ds_dir / "per_core_trackB_spearman.csv", index=False)

    plot_per_band_consistency(
        trackA_long, trackB_long,
        ds_dir / f"per_band_consistency.{fig_ext}", tag,
    )
    plot_reference_band_forest(
        trackA_long, trackB_long,
        ds_dir / f"reference_band_forest.{fig_ext}", tag,
    )
    rep = pick_representative_cores(trackA, cfg)
    rec_by_id = {rec.core_id: rec
                 for rec in iter_cores(manifest, include_excluded=False)}
    plot_representative_cores(
        rep, trackA, rec_by_id, ds, wn,
        ds_dir / f"representative_cores.{fig_ext}", tag,
        neg_cap, high_floor,
    )
    print(f"  representative cores: {rep}")


def main():
    parser = argparse.ArgumentParser(
        description="Stage 03 — within-core paired spectral signature (L1).")
    parser.add_argument(
        "-c", "--config", default=None,
        help="path to a config.yaml (default: ./config.yaml next to this script)")
    args = parser.parse_args()

    config_path = (Path(args.config).resolve() if args.config
                   else HERE / "config.yaml")
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text())

    out_root = (HERE / cfg["output_dir"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ds_factors = list(cfg.get("ds_factors", [4]))

    dataset = cfg.get("dataset", DEFAULT_DATASET)
    manifest = load_manifest(dataset)
    wn = load_wavenumbers(dataset)
    dataset_spec = get_dataset(dataset)
    print(f"Config:   {config_path}")
    print(f"Dataset:  {dataset}  →  {dataset_spec.manifest}")
    print(f"Manifest: {len(manifest)} cores, n_wavenumbers={wn.size} "
          f"({wn.min():.0f}-{wn.max():.0f} cm^-1)")
    print(f"ds_factors: {ds_factors}")

    for ds in ds_factors:
        ds_name = "raw" if ds == 1 else f"ds{ds}"
        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==== Stage 03 @ ds={ds}  ->  {ds_dir} ====")
        run_one_ds(cfg, ds, ds_dir, manifest, wn, dataset)

    print("\nStage03 done.")


if __name__ == "__main__":
    main()
