"""Project-level constants (non-path).

Dataset paths live in `_lib/datasets.py`. This module only holds protocol
constants: exclusions, OD thresholds, band annotations, RNG seed.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Exclusions (pre-registered, see METHODOLOGY §1)
# ---------------------------------------------------------------------------
# These cores / patients are dropped from BOTH the NN training pipeline and
# the PCA / spectroscopic analysis. Rationale: patient-level annotation/
# alignment-quality issues compromise the OD grouping variable, and the
# spatial FFPE/scan artifacts in 202H/J introduce non-tissue spectral
# contamination (e.g. 202J's 1620 cm-1 spike) that would mix into any
# pixel-level chemistry test.

EXCLUDED_PATIENT_IDS: set[int] = {210, 224}
EXCLUDED_CORE_IDS: set[str] = {"202H", "202J"}

EXCLUSION_REASONS: dict[str, str] = {
    "210": "OD annotation/alignment quality not validated",
    "224": "OD annotation/alignment quality not validated",
    "202H": "FFPE / scan artifact (rectangular high-absorbance region)",
    "202J": "FFPE / scan artifact (1620 cm-1 outlier peak, prominence 0.50 vs next 0.02)",
}

# ---------------------------------------------------------------------------
# OD thresholds (Track A binary; pre-registered with sensitivity grid)
# ---------------------------------------------------------------------------

OD_NEG_HI = 0.05       # OD < this => "negative"
OD_HIGH_LO = 0.25      # OD >= this => "high"
OD_THRESHOLD_GRID = (0.15, 0.20, 0.25, 0.30)   # Track A sensitivity

# ---------------------------------------------------------------------------
# Biological band annotations for plotting (cm-1)
# Bands inside the 1350-1490 cut window are commented out — they do not exist
# in trial3 data.
# ---------------------------------------------------------------------------

BAND_ANNOTATIONS: list[tuple[float, float, str, str]] = [
    (1700, 1760, "Lipid C=O",        "red"),
    (1620, 1700, "Amide I",          "blue"),
    (1500, 1570, "Amide II",         "orange"),
    (1280, 1340, "Amide III",        "brown"),
    (1200, 1280, "Phosphate II",     "green"),
    (1040, 1100, "PO / Glycogen",    "purple"),
    (1000, 1040, "C-O carbohydrate", "teal"),
]

# ---------------------------------------------------------------------------
# Random seed (single canonical seed for reproducibility)
# ---------------------------------------------------------------------------

RNG_SEED = 42
