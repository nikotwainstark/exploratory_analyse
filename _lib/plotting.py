"""Shared plotting helpers.

Three parallel output families, used symmetrically by stage01 (binary
partition) and stage02 (quartile partition):

  * **Spatial envelopes** — per-patient grid of core OD heatmaps with each
    bin drawn as a coloured filled region. `plot_patient_envelope_grid`.
  * **Mean spectra** — per-patient grid + pooled view. `plot_per_patient_spectra_grid`,
    `plot_pooled_spectra`.
  * **PCA on means** — small-n PCA of the (patient × bin) mean-spectrum table.
    `plot_pca_on_means`. Descriptive, not inferential (see METHODOLOGY §4 / §11).

All three families accept the same `bin_specs` so colour conventions stay
consistent between the spatial view, the spectral view, and the PCA view of
a given stage.
"""
from __future__ import annotations
from copy import copy
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from . import constants as C


# ---------------------------------------------------------------------------
# Bin specification (used by both envelope and spectra plotters)
# ---------------------------------------------------------------------------

BinSpec = Mapping[str, object]   # {"label": str, "color": str, "alpha": float}


# ---------------------------------------------------------------------------
# Colour map for OD heatmap background of envelope plots
# ---------------------------------------------------------------------------
# Grayscale chosen so coloured envelope overlays do not collide with the
# underlying map. Non-epi pixels render pure black (set_bad); epi pixels at
# OD=0 sit slightly above black (vmin shifted to -0.05) so the tissue
# silhouette stays visible without an explicit boundary line.
def _od_cmap() -> "plt.cm.colors.Colormap":
    cmap = copy(plt.get_cmap("gray"))
    cmap.set_bad("black")
    return cmap


# ---------------------------------------------------------------------------
# Sensitivity-grid contour style (stage01: 0.15 / 0.20 / 0.30 dashed lines)
# ---------------------------------------------------------------------------

_DEFAULT_SENS_STYLE = dict(color="lightgray", ls="--", lw=0.7, alpha=0.6)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def _grid_shape(n: int) -> tuple[int, int]:
    if n <= 0:
        return (1, 1)
    cols = int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    return rows, cols


def _save(fig, out_path: Path):
    suffix = Path(out_path).suffix.lower()
    save_kwargs: dict = {"bbox_inches": "tight"}
    if suffix in {".pdf", ".svg"}:
        save_kwargs["dpi"] = 300
    else:
        save_kwargs["dpi"] = 200
    fig.savefig(out_path, **save_kwargs)
    plt.close(fig)


def _insert_gaps(wn: np.ndarray, y: np.ndarray, gap_factor: float = 2.5):
    """Insert NaN where the wavenumber spacing jumps (e.g. trial3's cut at
    1350-1490 cm-1) so matplotlib breaks the line rather than drawing a
    spurious diagonal across the gap.
    """
    diffs = np.diff(wn)
    med = float(np.median(diffs))
    breaks = np.where(diffs > gap_factor * med)[0]
    if breaks.size == 0:
        return wn, y
    new_wn = np.insert(wn.astype(float), breaks + 1, np.nan)
    new_y = np.insert(y.astype(float), breaks + 1, np.nan)
    return new_wn, new_y


def _annotate_bands(ax):
    for w0, w1, _label, color in C.BAND_ANNOTATIONS:
        ax.axvspan(w0, w1, color=color, alpha=0.06)


# ---------------------------------------------------------------------------
# Spatial envelope grid (generic over bin partition)
# ---------------------------------------------------------------------------

def plot_patient_envelope_grid(
    patient_id: int,
    core_data: list[tuple[str, np.ndarray, np.ndarray]],   # (core_id, od, epi)
    bin_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    bin_specs: Sequence[BinSpec],
    out_path: Path,
    title: str,
    legend_extra: str = "",
    vmax: float | None = None,
    sensitivity_levels: Iterable[float] | None = None,
) -> None:
    """One figure per patient. Each subplot = one core's grayscale OD heatmap
    overlaid with one filled region per bin (using `bin_specs[i]["color"]`).

    Parameters
    ----------
    patient_id : for the suptitle
    core_data  : [(core_id, od[H,W], epi[H,W] bool), ...]
    bin_fn     : (od, epi) -> int8 array (-1 = skip, otherwise 0..n_bins-1)
    bin_specs  : ordered list of {"label", "color", "alpha"} dicts.
    sensitivity_levels : optional iso-OD dashed lines (e.g. {0.15, 0.20, 0.30})
    """
    n = len(core_data)
    if n == 0:
        return
    rows, cols = _grid_shape(n)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.2, rows * 3.2), squeeze=False)
    if vmax is None:
        valid_pool = [od[epi & np.isfinite(od)] for _, od, epi in core_data
                      if (epi & np.isfinite(od)).any()]
        if valid_pool:
            pooled = np.concatenate(valid_pool)
            vmax = float(max(0.3, np.percentile(pooled, 99)))
        else:
            vmax = 1.0
    cmap = _od_cmap()
    n_bins = len(bin_specs)
    for i, (core_id, od, epi) in enumerate(core_data):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        ax.set_facecolor("black")
        od_disp = np.where(epi & np.isfinite(od), od, np.nan)
        im = ax.imshow(od_disp, cmap=cmap, vmin=-0.05, vmax=vmax, interpolation="nearest")

        # Bin assignment for this core's pixels
        labels = bin_fn(od, epi & np.isfinite(od))
        for bi in range(n_bins):
            mask = labels == bi
            if not mask.any():
                continue
            spec = bin_specs[bi]
            rgba = mcolors.to_rgba(spec["color"], alpha=float(spec.get("alpha", 0.7)))
            overlay = np.zeros((*mask.shape, 4), dtype=np.float32)
            overlay[mask] = rgba
            ax.imshow(overlay, interpolation="nearest")

        # Optional iso-OD dashed lines (e.g. Track A sensitivity grid)
        if sensitivity_levels:
            od_for_contour = np.where(epi & np.isfinite(od), od, np.nan)
            for lev in sensitivity_levels:
                try:
                    ax.contour(
                        od_for_contour,
                        levels=[lev],
                        colors=[_DEFAULT_SENS_STYLE["color"]],
                        linewidths=_DEFAULT_SENS_STYLE["lw"],
                        linestyles=_DEFAULT_SENS_STYLE["ls"],
                        alpha=_DEFAULT_SENS_STYLE["alpha"],
                    )
                except Exception:
                    pass

        valid = epi & np.isfinite(od)
        n_epi = int(valid.sum())
        per_bin_counts = []
        if n_epi:
            for bi in range(n_bins):
                cnt = int((labels[valid] == bi).sum())
                per_bin_counts.append(f"{bin_specs[bi]['label']}={cnt}")
        count_line = "  ".join(per_bin_counts) if per_bin_counts else ""
        ax.set_title(f"{core_id}  n={n_epi}\n{count_line}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    # blank unused
    for j in range(n, rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")
        axes[r][c].set_facecolor("black")
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
    cbar.set_label("OD (smoothed)")
    legend_parts = [
        f"{s['label']}: {s['color']}" for s in bin_specs
    ]
    extra = ("    " + legend_extra) if legend_extra else ""
    fig.suptitle(
        f"Patient {patient_id} — {title}\n"
        + "    ".join(legend_parts)
        + extra
        + "    (background grayscale = OD; black = non-epi)",
        fontsize=10,
    )
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# Mean-spectra grid (per-patient) and pooled view
# ---------------------------------------------------------------------------

def plot_per_patient_spectra_grid(
    means: Mapping[tuple[int, int], np.ndarray],
    wn: np.ndarray,
    patients: Sequence[int],
    bin_specs: Sequence[BinSpec],
    out_path: Path,
    title: str,
    ylabel: str,
    kind: str = "raw",   # "raw" or "diff_vs_first"
) -> None:
    """Per-patient subplot grid; one line per bin's mean spectrum.

    means : {(patient_id, bin_idx): spectrum[K]}
    bin_specs : ordered list of {"label", "color"} (alpha ignored here)
    kind : "raw" plots one line per bin
           "diff_vs_first" plots (bin_k - bin_0) for k >= 1 (skips bin 0)
    """
    rows, cols = _grid_shape(len(patients))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.4, rows * 2.6),
                             sharex=True, squeeze=False)
    n_bins = len(bin_specs)
    for i, pid in enumerate(patients):
        r, c = divmod(i, cols)
        ax = axes[r][c]
        if kind == "raw":
            for b in range(n_bins):
                m = means.get((pid, b))
                if m is None:
                    continue
                wnp, yp = _insert_gaps(wn, m)
                ax.plot(wnp, yp, color=bin_specs[b]["color"], linewidth=1.0,
                        label=bin_specs[b]["label"] if i == 0 else None)
        else:  # diff_vs_first
            m0 = means.get((pid, 0))
            if m0 is None:
                ax.text(0.5, 0.5, f"P{pid}: no {bin_specs[0]['label']} pixels",
                        transform=ax.transAxes, ha="center", va="center", fontsize=8)
            else:
                for b in range(1, n_bins):
                    m = means.get((pid, b))
                    if m is None:
                        continue
                    wnp, yp = _insert_gaps(wn, m - m0)
                    ax.plot(wnp, yp, color=bin_specs[b]["color"], linewidth=1.0,
                            label=f"{bin_specs[b]['label']} - {bin_specs[0]['label']}"
                                  if i == 0 else None)
                ax.axhline(0, color="black", alpha=0.3, linewidth=0.5)
        _annotate_bands(ax)
        ax.invert_xaxis()
        ax.set_title(f"P{pid}", fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
    for j in range(len(patients), rows * cols):
        r, c = divmod(j, cols)
        axes[r][c].axis("off")
    handles, labels = [], []
    for ax in axes.flat:
        h, lab = ax.get_legend_handles_labels()
        for hh, ll in zip(h, lab):
            if ll not in labels:
                handles.append(hh); labels.append(ll)
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                   bbox_to_anchor=(0.5, 1.01), fontsize=9, frameon=False)
    fig.supxlabel("Wavenumber (cm$^{-1}$)")
    fig.supylabel(ylabel)
    fig.suptitle(title, fontsize=11, y=1.02)
    plt.tight_layout(rect=(0, 0, 1, 0.98))
    _save(fig, out_path)


def plot_pooled_spectra(
    pooled_means: Mapping[int, np.ndarray],
    pooled_n: Mapping[int, int],
    wn: np.ndarray,
    bin_specs: Sequence[BinSpec],
    out_path: Path,
    title_left: str,
    title_right: str,
    ylabel_left: str = "Pooled mean spectrum",
    ylabel_right: str | None = None,
) -> None:
    """1x2 pooled view: raw means | (bin_k - bin_0) diffs."""
    n_bins = len(bin_specs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for b in range(n_bins):
        m = pooled_means.get(b)
        if m is None:
            continue
        wnp, yp = _insert_gaps(wn, m)
        axes[0].plot(wnp, yp, color=bin_specs[b]["color"], linewidth=1.6,
                     label=f"{bin_specs[b]['label']}  (n={pooled_n[b]:,})")
    _annotate_bands(axes[0])
    axes[0].invert_xaxis()
    axes[0].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[0].set_ylabel(ylabel_left)
    axes[0].set_title(title_left)
    axes[0].grid(alpha=0.3); axes[0].legend(fontsize=9)

    m0 = pooled_means.get(0)
    if m0 is not None:
        for b in range(1, n_bins):
            m = pooled_means.get(b)
            if m is None:
                continue
            wnp, yp = _insert_gaps(wn, m - m0)
            axes[1].plot(wnp, yp, color=bin_specs[b]["color"], linewidth=1.6,
                         label=f"{bin_specs[b]['label']} - {bin_specs[0]['label']}")
    _annotate_bands(axes[1])
    axes[1].axhline(0, color="black", alpha=0.3, linewidth=0.5)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[1].set_ylabel(ylabel_right or f"Pooled (bin - {bin_specs[0]['label']})")
    axes[1].set_title(title_right)
    axes[1].grid(alpha=0.3); axes[1].legend(fontsize=9)
    plt.tight_layout()
    _save(fig, out_path)


# ---------------------------------------------------------------------------
# PCA on (patient x bin) mean spectra — descriptive
# ---------------------------------------------------------------------------

def plot_pca_on_means(
    means: Mapping[tuple[int, int], np.ndarray],
    wn: np.ndarray,
    bin_specs: Sequence[BinSpec],
    out_path: Path,
    title: str,
    z_score: bool = False,
    draw_trajectories: bool = False,
    std_floor_pctl: float = 10.0,
) -> dict:
    """PCA on the small (patient × bin) mean-spectrum table; draws a 3-panel figure
    (PC1/PC2 scatter | PC1+PC2 loadings | variance explained bar) and returns
    a dict of summary stats.

    z_score : if True, per-band z-score across the table BEFORE PCA. Std is
              floored at `std_floor_pctl` percentile to avoid blowing up
              ultra-low-variance bands.
    draw_trajectories : if True, connect a patient's bins (Q1 -> Q4) with a
              thin gray line in the scatter (Stage 02 use-case).
    """
    from sklearn.decomposition import PCA

    rows: list[np.ndarray] = []
    row_meta: list[tuple[int, int]] = []
    for (pid, b), m in sorted(means.items()):
        rows.append(m)
        row_meta.append((pid, b))
    if len(rows) < 2:
        # not enough observations; emit a placeholder
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, f"PCA skipped: n_obs={len(rows)} < 2",
                ha="center", va="center", fontsize=11)
        ax.axis("off")
        _save(fig, out_path)
        return {"n_obs": len(rows)}

    X = np.asarray(rows, dtype=np.float64)
    n_obs, n_wavenumbers = X.shape
    n_floored = 0
    if z_score:
        band_mean = X.mean(axis=0, keepdims=True)
        band_std = X.std(axis=0, keepdims=True)
        floor = float(np.percentile(band_std, std_floor_pctl))
        band_std_floored = np.maximum(band_std, floor)
        X = (X - band_mean) / band_std_floored
        n_floored = int((band_std < floor).sum())

    n_comp = min(5, n_obs - 1, n_wavenumbers)
    pca = PCA(n_components=n_comp).fit(X)
    Z = pca.transform(X)

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.3),
        gridspec_kw={"width_ratios": [1.0, 1.5, 0.6]},
    )

    # ---- PC1 vs PC2 scatter ----
    bins_seen: set[int] = set()
    for (pid, b), z in zip(row_meta, Z):
        spec = bin_specs[b]
        is_first_of_bin = b not in bins_seen
        bins_seen.add(b)
        axes[0].scatter(z[0], z[1], c=spec["color"], s=70,
                        edgecolor="black", linewidth=0.5,
                        label=spec["label"] if is_first_of_bin else None)
        axes[0].annotate(f"P{pid}", (z[0], z[1]), fontsize=6.5, alpha=0.6,
                         xytext=(3, 3), textcoords="offset points")
    if draw_trajectories:
        per_pid: dict[int, dict[int, np.ndarray]] = {}
        for (pid, b), z in zip(row_meta, Z):
            per_pid.setdefault(pid, {})[b] = z
        for pid, bins in per_pid.items():
            sb = sorted(bins.keys())
            if len(sb) < 2:
                continue
            xs = [bins[b][0] for b in sb]
            ys = [bins[b][1] for b in sb]
            axes[0].plot(xs, ys, color="gray", alpha=0.35, linewidth=0.8, zorder=0)
    axes[0].axhline(0, color="black", alpha=0.3, lw=0.4)
    axes[0].axvline(0, color="black", alpha=0.3, lw=0.4)
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")

    # ---- PC1 + PC2 loadings ----
    for pc, color, label in [(0, "tab:blue", "PC1"), (1, "tab:orange", "PC2")]:
        wnp, yp = _insert_gaps(wn, pca.components_[pc])
        axes[1].plot(wnp, yp, color=color, lw=1.2,
                     label=f"{label} ({pca.explained_variance_ratio_[pc]*100:.1f}%)")
    _annotate_bands(axes[1])
    axes[1].axhline(0, color="black", alpha=0.3, lw=0.4)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[1].set_ylabel("Loading")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    # ---- Variance explained bar ----
    axes[2].bar(range(1, n_comp + 1),
                np.asarray(pca.explained_variance_ratio_) * 100,
                color="slategray")
    axes[2].set_xticks(range(1, n_comp + 1))
    axes[2].set_xlabel("PC #")
    axes[2].set_ylabel("Variance explained (%)")
    axes[2].grid(alpha=0.3, axis="y")

    z_tag = (f"per-band z-scored (n_floored = {n_floored} of {n_wavenumbers} bands)"
             if z_score else "raw amplitude")
    fig.suptitle(f"{title}  —  {z_tag}  (n_obs = {n_obs})", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out_path)

    return {
        "n_obs": n_obs,
        "n_components": n_comp,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "n_bands_floored": n_floored,
    }


# ---------------------------------------------------------------------------
# PCA on individual pixels (cloud scatter + 95% confidence ellipse per bin)
# ---------------------------------------------------------------------------

def _confidence_ellipse(ax, pts: np.ndarray, color: str, conf: float = 0.95,
                        face_alpha: float = 0.10, edge_alpha: float = 0.9):
    """Add a `conf`-fraction Gaussian data-containment ellipse for 2D `pts`."""
    from matplotlib.patches import Ellipse
    from scipy.stats import chi2

    if pts.shape[0] < 3:
        return
    mean = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = eigvals.argsort()[::-1]
    eigvals = np.maximum(eigvals[order], 0.0)
    eigvecs = eigvecs[:, order]
    angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
    factor = float(np.sqrt(chi2.ppf(conf, df=2)))
    width = 2 * factor * float(np.sqrt(eigvals[0]))
    height = 2 * factor * float(np.sqrt(eigvals[1]))
    ax.add_patch(Ellipse(
        xy=tuple(mean), width=width, height=height, angle=angle,
        facecolor=color, alpha=face_alpha,
        edgecolor=color, linewidth=1.6,
    ))
    # Ellipse edge again at higher alpha to be visible without facecolor blur
    ax.add_patch(Ellipse(
        xy=tuple(mean), width=width, height=height, angle=angle,
        facecolor="none", edgecolor=color, linewidth=1.6, alpha=edge_alpha,
    ))


def plot_pca_on_pixel_cloud(
    cloud_per_cell: Mapping[tuple[int, int], np.ndarray],
    wn: np.ndarray,
    bin_specs: Sequence[BinSpec],
    out_path: Path,
    title: str,
    z_score: bool = False,
    std_floor_pctl: float = 10.0,
    conf_ellipse: float = 0.95,
    marker_size: float = 4.0,
    marker_alpha: float = 0.25,
) -> dict:
    """PCA on the **pixel cloud** — each row is one sampled pixel from one
    (patient, bin) cell. Each bin gets a 95% data-containment ellipse drawn
    on the scatter; the loading + variance-explained panels mirror
    `plot_pca_on_means`.

    cloud_per_cell : {(pid, b): (n_cell, K) float}.  All rows are concatenated
                     into a single PCA input matrix.
    """
    from sklearn.decomposition import PCA

    rows: list[np.ndarray] = []
    bin_idx_per_row: list[int] = []
    for (_pid, b), cloud in sorted(cloud_per_cell.items()):
        if cloud is None or len(cloud) == 0:
            continue
        rows.append(cloud.astype(np.float64))
        bin_idx_per_row.extend([b] * cloud.shape[0])
    if not rows:
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.text(0.5, 0.5, "PCA cloud skipped: empty input",
                ha="center", va="center", fontsize=11)
        ax.axis("off")
        _save(fig, out_path)
        return {"n_obs": 0}

    X = np.concatenate(rows, axis=0)
    n_obs, n_wavenumbers = X.shape
    bin_arr = np.asarray(bin_idx_per_row, dtype=np.int32)

    n_floored = 0
    if z_score:
        band_mean = X.mean(axis=0, keepdims=True)
        band_std = X.std(axis=0, keepdims=True)
        floor = float(np.percentile(band_std, std_floor_pctl))
        band_std_floored = np.maximum(band_std, floor)
        X = (X - band_mean) / band_std_floored
        n_floored = int((band_std < floor).sum())

    n_comp = min(5, n_obs - 1, n_wavenumbers)
    pca = PCA(n_components=n_comp).fit(X)
    Z = pca.transform(X)

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 4.3),
        gridspec_kw={"width_ratios": [1.0, 1.5, 0.6]},
    )

    # ---- scatter + 95% ellipse per bin ----
    for b, spec in enumerate(bin_specs):
        m = bin_arr == b
        if not m.any():
            continue
        pts = Z[m, :2]
        axes[0].scatter(pts[:, 0], pts[:, 1],
                        c=spec["color"], s=marker_size, alpha=marker_alpha,
                        edgecolors="none", label=f"{spec['label']}  (n={int(m.sum()):,})")
        _confidence_ellipse(axes[0], pts, color=spec["color"], conf=conf_ellipse)

    axes[0].axhline(0, color="black", alpha=0.3, lw=0.4)
    axes[0].axvline(0, color="black", alpha=0.3, lw=0.4)
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, loc="best")
    axes[0].set_title(f"PC1 vs PC2 (95% ellipse per bin)")

    # ---- loadings ----
    for pc, color, label in [(0, "tab:blue", "PC1"), (1, "tab:orange", "PC2")]:
        wnp, yp = _insert_gaps(wn, pca.components_[pc])
        axes[1].plot(wnp, yp, color=color, lw=1.2,
                     label=f"{label} ({pca.explained_variance_ratio_[pc]*100:.1f}%)")
    _annotate_bands(axes[1])
    axes[1].axhline(0, color="black", alpha=0.3, lw=0.4)
    axes[1].invert_xaxis()
    axes[1].set_xlabel("Wavenumber (cm$^{-1}$)")
    axes[1].set_ylabel("Loading")
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    # ---- variance bar ----
    axes[2].bar(range(1, n_comp + 1),
                np.asarray(pca.explained_variance_ratio_) * 100,
                color="slategray")
    axes[2].set_xticks(range(1, n_comp + 1))
    axes[2].set_xlabel("PC #")
    axes[2].set_ylabel("Variance explained (%)")
    axes[2].grid(alpha=0.3, axis="y")

    z_tag = (f"per-band z-scored (n_floored = {n_floored} of {n_wavenumbers} bands)"
             if z_score else "raw amplitude")
    fig.suptitle(f"{title}  —  {z_tag}  (n_pixels = {n_obs:,})", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    _save(fig, out_path)

    return {
        "n_obs": int(n_obs),
        "n_components": n_comp,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "n_bands_floored": n_floored,
        "conf_ellipse": conf_ellipse,
    }
