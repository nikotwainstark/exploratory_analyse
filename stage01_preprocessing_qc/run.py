"""Stage 01 — Preprocessing QC + binary partition view (Track A protocol).

For each ds factor in `config.yaml::ds_factors` (default {1, 2, 4, 8}), produces
a complete output set under `outputs/<ds_subdir>/`:

    summary.csv                          per-core counts (at this ds)
    patient_counts.csv                   per-patient roll-up
    cohort_summary.txt                   one-screen narrative
    od_hist.pdf                          per-pixel OD distribution
    counts_by_patient.pdf                n_cores / high / neg bars per patient
    od_envelopes_per_patient/P*.pdf      spatial: blue (neg) / red (high) fills
    mean_spectra_per_patient_binary.csv  per-(patient, class) mean spectrum
    mean_spectra_pooled_binary.csv       pooled per-class mean spectrum
    mean_spectra_by_class.pdf            per-patient grid (neg, high)
    diff_high_minus_neg.pdf              per-patient (high − neg)
    mean_spectra_pooled_binary.pdf       1×2 pooled view
    pca_on_class_means_{raw,zscored}.pdf PCA on (patient × class) means
    pca_on_class_means_summary.json      explained-variance + n_obs
    pca_on_class_cloud_{raw,zscored}.pdf PCA on the pixel cloud (200 px / cell)
    pca_on_class_cloud_summary.json      same, for the cloud view

Files written outside any ds-subdir (cohort-wide policy, not data-derived):
    exclusion_log.csv

ds=1 is written into `outputs/raw/`; ds>1 into `outputs/ds<N>/`.
ds=4 is the canonical / headline scale (matches NN trial3).
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _lib import constants as C  # noqa: E402
from _lib.datasets import DEFAULT_DATASET, get_dataset  # noqa: E402
from _lib.io import (  # noqa: E402
    load_manifest,
    load_wavenumbers,
    iter_cores,
    load_core_triplet,
)
from _lib.aggregation import (  # noqa: E402
    accumulate_per_patient_spectra_stratified,
    pooled_from_accum,
)
from _lib.plotting import (  # noqa: E402
    plot_patient_envelope_grid,
    plot_per_patient_spectra_grid,
    plot_pooled_spectra,
    plot_pca_on_means,
    plot_pca_on_pixel_cloud,
)


HERE = Path(__file__).resolve().parent


BIN_SPECS_BINARY = [
    {"label": "neg",  "color": "blue", "alpha": 0.7},
    {"label": "high", "color": "red",  "alpha": 0.7},
]


def make_binary_bin_fn(neg_cap: float, high_floor: float):
    """Factory: returns a (od, valid_mask) → labels function with
    0 = neg (OD < neg_cap), 1 = high (OD ≥ high_floor), -1 = skip."""
    def binary_bin_fn(od: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
        labels = np.full(od.shape, -1, dtype=np.int8)
        finite = valid_mask & np.isfinite(od)
        labels[finite & (od < neg_cap)] = 0
        labels[finite & (od >= high_floor)] = 1
        return labels
    return binary_bin_fn


# Default-threshold instance (protocol 0.05 / 0.25); used by interactive.py.
binary_bin_fn = make_binary_bin_fn(C.OD_NEG_HI, C.OD_HIGH_LO)


def _per_core_stats(hs, epi, od,
                    neg_cap: float = C.OD_NEG_HI,
                    high_floor: float = C.OD_HIGH_LO) -> dict:
    height, width, n_wavenumbers = hs.shape
    n_pixels = height * width
    n_epi = int(epi.sum())
    valid = epi & np.isfinite(od)
    od_epi = od[valid]
    n_valid_od = int(valid.sum())
    n_high = int((od_epi >= high_floor).sum())
    n_neg = int((od_epi < neg_cap).sum())
    if n_valid_od == 0:
        od_mean = od_p50 = od_p90 = od_p99 = float("nan")
    else:
        od_mean = float(od_epi.mean())
        od_p50, od_p90, od_p99 = (float(v) for v in np.percentile(od_epi, [50, 90, 99]))
    nonzero_in_epi = np.any(hs != 0, axis=2) & epi
    n_nonzero_epi = int(nonzero_in_epi.sum())
    return dict(
        H=height, W=width, n_wavenumbers=n_wavenumbers, n_pixels=n_pixels,
        n_epi=n_epi, n_epi_nonzero=n_nonzero_epi,
        n_valid_od=n_valid_od, n_high=n_high, n_neg=n_neg,
        od_mean=od_mean, od_p50=od_p50, od_p90=od_p90, od_p99=od_p99,
    )


def _write_exclusion_log(manifest: pd.DataFrame, out_path: Path) -> int:
    rows = []
    for _, manifest_row in manifest.iterrows():
        core_id = str(manifest_row["CORE_ID"])
        patient_id = int(manifest_row["PATIENT_ID"])
        if patient_id in C.EXCLUDED_PATIENT_IDS:
            rows.append(
                (core_id, patient_id, "patient_excluded",
                 C.EXCLUSION_REASONS[str(patient_id)])
            )
        elif core_id in C.EXCLUDED_CORE_IDS:
            rows.append(
                (core_id, patient_id, "core_excluded",
                 C.EXCLUSION_REASONS[core_id])
            )
    pd.DataFrame(rows, columns=["CORE_ID", "PATIENT_ID", "kind", "reason"]).to_csv(
        out_path, index=False
    )
    return len(rows)


def run_one_ds(cfg: dict, ds: int, ds_dir: Path, manifest: pd.DataFrame,
               wn: np.ndarray, n_total_cores: int, dataset: str) -> None:
    """Produce the full Stage-01 output set at one ds factor."""
    n_wavenumbers = wn.size
    fig_ext = "pdf" if cfg.get("vector_summary_figures", True) else "png"
    min_epi = int(cfg["min_epi_pixels_warn"])
    tag = f"{dataset} + ds={ds}"
    neg_cap = float(cfg.get("od_neg_cap", C.OD_NEG_HI))
    high_floor = float(cfg.get("od_high_floor", C.OD_HIGH_LO))
    bin_fn = make_binary_bin_fn(neg_cap, high_floor)

    # ---------- streaming pass: per-core stats + OD pool + cached maps ----------
    per_core_rows: list[dict] = []
    od_all_pixels: list[np.ndarray] = []
    missing_or_bad: list[str] = []
    warn_low_epi: list[str] = []
    per_patient_cores: dict[int, list[tuple[str, np.ndarray, np.ndarray]]] = {}

    for rec in iter_cores(manifest, include_excluded=False):
        triplet = load_core_triplet(rec, downsample_factor=ds)
        if triplet is None:
            missing_or_bad.append(rec.core_id)
            continue
        hs, epi, od = triplet
        core_stats = _per_core_stats(hs, epi, od, neg_cap, high_floor)
        core_stats.update(CORE_ID=rec.core_id, PATIENT_ID=rec.patient_id)
        per_core_rows.append(core_stats)
        if core_stats["n_epi"] < min_epi:
            warn_low_epi.append(rec.core_id)
        valid = epi & np.isfinite(od)
        if valid.any():
            od_all_pixels.append(od[valid].astype(np.float32))
        per_patient_cores.setdefault(rec.patient_id, []).append(
            (rec.core_id, od.copy(), epi.copy())
        )

    if missing_or_bad:
        print(f"  WARN: {len(missing_or_bad)} cores failed to load: {missing_or_bad}")
    if warn_low_epi:
        print(f"  WARN: {len(warn_low_epi)} cores with epi<{min_epi}: {warn_low_epi}")

    summary = (pd.DataFrame(per_core_rows)
               .sort_values(["PATIENT_ID", "CORE_ID"])
               .reset_index(drop=True))
    cols = ["PATIENT_ID", "CORE_ID", "H", "W", "n_wavenumbers",
            "n_epi", "n_epi_nonzero",
            "n_valid_od", "n_high", "n_neg",
            "od_mean", "od_p50", "od_p90", "od_p99"]
    summary[cols].to_csv(ds_dir / "summary.csv", index=False)

    patient_summary = summary.groupby("PATIENT_ID").agg(
        n_cores=("CORE_ID", "nunique"),
        n_epi=("n_epi", "sum"),
        n_valid_od=("n_valid_od", "sum"),
        n_high=("n_high", "sum"),
        n_neg=("n_neg", "sum"),
        od_mean=("od_mean", "mean"),
        od_p90_max=("od_p90", "max"),
    ).reset_index()
    patient_summary["has_both_classes"] = (
        (patient_summary["n_high"] > 0) & (patient_summary["n_neg"] > 0)
    )
    patient_summary.to_csv(ds_dir / "patient_counts.csv", index=False)

    # ---------- cohort summary ----------
    n_patients = patient_summary["PATIENT_ID"].nunique()
    n_cores = len(summary)
    n_pat_both = int(patient_summary["has_both_classes"].sum())
    total_epi = int(summary["n_epi"].sum())
    total_valid_od = int(summary["n_valid_od"].sum())
    total_high = int(summary["n_high"].sum())
    total_neg = int(summary["n_neg"].sum())
    txt = [
        f"Cohort summary  ({tag})",
        "=" * 60,
        f"Wavenumbers:     {n_wavenumbers}  ({wn.min():.0f}-{wn.max():.0f} cm^-1)",
        f"Exclusions:      patients={sorted(C.EXCLUDED_PATIENT_IDS)}, "
        f"cores={sorted(C.EXCLUDED_CORE_IDS)} "
        f"({n_total_cores - n_cores} cores dropped)",
        "",
        f"Patients kept:   {n_patients}",
        f"Cores kept:      {n_cores}",
        f"Epi pixels:      {total_epi:,}",
        f"Valid-OD epi:    {total_valid_od:,}",
        f"  OD < {neg_cap}:  {total_neg:,}  ({100*total_neg/max(total_valid_od,1):.1f}%)",
        f"  OD >= {high_floor}: {total_high:,}  ({100*total_high/max(total_valid_od,1):.1f}%)",
        f"Patients with both classes (Track A eligible): {n_pat_both}/{n_patients}",
    ]
    (ds_dir / "cohort_summary.txt").write_text("\n".join(txt) + "\n")
    for line in txt:
        print("  " + line)

    # ---------- OD histogram ----------
    od_concat = np.concatenate(od_all_pixels) if od_all_pixels else np.array([])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(od_concat, bins=cfg["od_hist_edges"], color="steelblue",
            edgecolor="black", alpha=0.85)
    ax.set_yscale("log")
    ax.axvline(neg_cap, color="tab:blue", ls="--", alpha=0.6,
               label=f"neg ceiling {neg_cap}")
    ax.axvline(high_floor, color="tab:red", ls="--", alpha=0.6,
               label=f"high floor  {high_floor}")
    ax.set_xlabel("OD (pimonidazole DAB, smoothed)")
    ax.set_ylabel("epi pixels (log)")
    ax.set_title(f"OD distribution — {n_cores} cores, {n_patients} patients "
                 f"({tag})")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(ds_dir / f"od_hist.{fig_ext}", dpi=200, bbox_inches="tight")
    plt.close()

    # ---------- per-patient bars ----------
    patient_summary_sorted = patient_summary.sort_values("PATIENT_ID")
    fig, axes = plt.subplots(2, 1, figsize=(max(8, 0.35 * len(patient_summary_sorted)), 6.5),
                             sharex=True)
    x = np.arange(len(patient_summary_sorted))
    axes[0].bar(x, patient_summary_sorted["n_cores"], color="slategray")
    axes[0].set_ylabel("# cores")
    axes[0].set_title(f"Per-patient inventory ({tag})")
    axes[0].grid(alpha=0.3, axis="y")
    axes[1].bar(x, patient_summary_sorted["n_high"], color="tab:red",
                label=f"high (OD>={high_floor})")
    axes[1].bar(x, patient_summary_sorted["n_neg"], color="tab:blue", alpha=0.6,
                bottom=patient_summary_sorted["n_high"],
                label=f"neg  (OD<{neg_cap})")
    axes[1].set_ylabel("# epi pixels"); axes[1].set_yscale("log")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(patient_summary_sorted["PATIENT_ID"], rotation=90)
    axes[1].set_xlabel("PATIENT_ID")
    axes[1].legend(); axes[1].grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(ds_dir / f"counts_by_patient.{fig_ext}", dpi=200, bbox_inches="tight")
    plt.close()

    # ---------- spatial envelopes ----------
    if cfg.get("draw_envelope_figures", True):
        env_dir = ds_dir / "od_envelopes_per_patient"
        env_dir.mkdir(exist_ok=True)
        envelope_fmt = str(cfg.get("envelope_format", "pdf")).lower().lstrip(".")
        sensitivity_levels = cfg.get("sensitivity_iso_levels", [0.15, 0.20, 0.30])
        for patient_id in sorted(per_patient_cores.keys()):
            core_data = sorted(per_patient_cores[patient_id], key=lambda t: t[0])
            plot_patient_envelope_grid(
                patient_id=patient_id,
                core_data=core_data,
                bin_fn=bin_fn,
                bin_specs=BIN_SPECS_BINARY,
                out_path=env_dir / f"P{patient_id}.{envelope_fmt}",
                title=(f"OD heatmaps + Track A envelopes ({tag}) — "
                       f"OD<{neg_cap} blue, OD≥{high_floor} red"),
                legend_extra=f"gray dashed: {sensitivity_levels} (sensitivity grid)",
                sensitivity_levels=sensitivity_levels,
            )

    # ---------- binary mean spectra (stratified-by-core reservoir) ----------
    if cfg.get("draw_spectra_figures", True):
        sample_cap = cfg.get("sample_pixels_per_bin", 5000)
        cloud_cap = cfg.get("pca_cloud_pixels_per_bin", 200)
        accum, _ = accumulate_per_patient_spectra_stratified(
            manifest=manifest,
            bin_fn=bin_fn,
            n_bins=len(BIN_SPECS_BINARY),
            n_wavenumbers=n_wavenumbers,
            cache_maps=False,
            downsample_factor=ds,
            sample_pixels_per_bin=sample_cap,
            pca_cloud_pixels_per_bin=cloud_cap,
        )
        means: dict[tuple[int, int], np.ndarray] = {}
        clouds: dict[tuple[int, int], np.ndarray] = {}
        mean_spectra_rows = []
        wn_cols = [f"wn_{int(round(w))}" for w in wn]
        for (patient_id, bin_idx), cell in sorted(accum.items()):
            mean_spectrum = cell["sum"] / max(cell["n_sampled"], 1)
            means[(patient_id, bin_idx)] = mean_spectrum
            clouds[(patient_id, bin_idx)] = cell["cloud"]
            row = {"PATIENT_ID": patient_id,
                   "class": BIN_SPECS_BINARY[bin_idx]["label"],
                   "n_seen": cell["n_seen"],
                   "n_sampled": cell["n_sampled"],
                   "k_cores": cell["k_cores"]}
            row.update({wn_cols[k]: float(mean_spectrum[k])
                        for k in range(n_wavenumbers)})
            mean_spectra_rows.append(row)
        pd.DataFrame(mean_spectra_rows).to_csv(
            ds_dir / "mean_spectra_per_patient_binary.csv", index=False)

        pooled_means, pooled_n = pooled_from_accum(
            accum, len(BIN_SPECS_BINARY), n_wavenumbers
        )
        pooled_csv_rows = []
        for bin_idx in range(len(BIN_SPECS_BINARY)):
            row = {"class": BIN_SPECS_BINARY[bin_idx]["label"],
                   "n_sampled": pooled_n[bin_idx]}
            row.update({wn_cols[k]: float(pooled_means[bin_idx][k])
                        for k in range(n_wavenumbers)})
            pooled_csv_rows.append(row)
        pd.DataFrame(pooled_csv_rows).to_csv(
            ds_dir / "mean_spectra_pooled_binary.csv", index=False)

        patients_in_grid = sorted({pid for (pid, _) in means.keys()})
        plot_per_patient_spectra_grid(
            means=means, wn=wn, patients=patients_in_grid,
            bin_specs=BIN_SPECS_BINARY,
            out_path=ds_dir / f"mean_spectra_by_class.{fig_ext}",
            title=(f"Stage01 (binary, {tag}): mean spectrum per patient "
                   f"— neg vs high"),
            ylabel=f"Mean spectrum ({dataset})",
            kind="raw",
        )
        plot_per_patient_spectra_grid(
            means=means, wn=wn, patients=patients_in_grid,
            bin_specs=BIN_SPECS_BINARY,
            out_path=ds_dir / f"diff_high_minus_neg.{fig_ext}",
            title=f"Stage01 (binary, {tag}): high − neg per patient",
            ylabel="Mean spectrum (high − neg)",
            kind="diff_vs_first",
        )
        plot_pooled_spectra(
            pooled_means=pooled_means, pooled_n=pooled_n, wn=wn,
            bin_specs=BIN_SPECS_BINARY,
            out_path=ds_dir / f"mean_spectra_pooled_binary.{fig_ext}",
            title_left=f"All patients pooled — mean spectrum by class ({tag})",
            title_right="Pooled (high − neg)",
            ylabel_right="Pooled (high − neg)",
        )

        # ---- PCA on (patient × class) means ----
        # `view` distinguishes raw amplitude vs per-band z-scored — don't
        # collide with the outer `tag` (dataset + ds string).
        pca_summary = {}
        for view, zscore in [("raw", False), ("zscored", True)]:
            pca_result = plot_pca_on_means(
                means=means, wn=wn, bin_specs=BIN_SPECS_BINARY,
                out_path=ds_dir / f"pca_on_class_means_{view}.{fig_ext}",
                title=f"Stage01 PCA on (patient × class) mean spectra — {tag}",
                z_score=zscore,
                draw_trajectories=False,
            )
            pca_summary[view] = pca_result
        (ds_dir / "pca_on_class_means_summary.json").write_text(
            json.dumps(pca_summary, indent=2)
        )

        # ---- PCA on pixel cloud (one point = one sampled pixel) ----
        cloud_summary = {}
        for view, zscore in [("raw", False), ("zscored", True)]:
            pca_result = plot_pca_on_pixel_cloud(
                cloud_per_cell=clouds, wn=wn, bin_specs=BIN_SPECS_BINARY,
                out_path=ds_dir / f"pca_on_class_cloud_{view}.{fig_ext}",
                title=(f"Stage01 PCA on pixel cloud "
                       f"({cloud_cap} pixels per (patient × class), {tag})"),
                z_score=zscore,
            )
            cloud_summary[view] = pca_result
        (ds_dir / "pca_on_class_cloud_summary.json").write_text(
            json.dumps(cloud_summary, indent=2)
        )


def main(config_path: Path | str | None = None):
    """Run Stage 01. `config_path` defaults to ./config.yaml beside this
    script; pass a different one (or use --config) to run an ablation. Outputs
    land next to the chosen config file, so an ablation config writes into its
    own folder."""
    if config_path is None:
        parser = argparse.ArgumentParser(
            description="Stage 01 — preprocessing QC + binary partition.")
        parser.add_argument(
            "-c", "--config", default=None,
            help="config.yaml path (default: ./config.yaml beside this script)")
        args = parser.parse_args()
        config_path = (Path(args.config).resolve() if args.config
                       else HERE / "config.yaml")
    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise SystemExit(f"Config not found: {config_path}")
    cfg = yaml.safe_load(config_path.read_text())

    out_root = (config_path.parent / cfg["output_dir"]).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    ds_factors = list(cfg.get("ds_factors", [4]))

    dataset = cfg.get("dataset", DEFAULT_DATASET)
    manifest = load_manifest(dataset)
    wn = load_wavenumbers(dataset)
    n_total_cores = len(manifest)

    dataset_spec = get_dataset(dataset)
    neg_cap = float(cfg.get("od_neg_cap", C.OD_NEG_HI))
    high_floor = float(cfg.get("od_high_floor", C.OD_HIGH_LO))
    print(f"Config:     {config_path}")
    print(f"Dataset:    {dataset}  →  {dataset_spec.manifest}")
    print(f"Thresholds: neg < {neg_cap},  high >= {high_floor}")
    print(f"Cores in manifest: {n_total_cores}, "
          f"n_wavenumbers={wn.size} "
          f"({wn.min():.0f}-{wn.max():.0f} cm-1)")
    print(f"ds_factors: {ds_factors}")

    n_excl = _write_exclusion_log(manifest, out_root / "exclusion_log.csv")
    print(f"Exclusions: {n_excl} cores -> {out_root / 'exclusion_log.csv'}")

    for ds in ds_factors:
        ds_name = "raw" if ds == 1 else f"ds{ds}"
        ds_dir = out_root / ds_name
        ds_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n==== Stage 01 @ ds={ds}  ->  {ds_dir} ====")
        run_one_ds(cfg, ds, ds_dir, manifest, wn, n_total_cores, dataset)

    print("\nStage01 done.")


if __name__ == "__main__":
    main()
