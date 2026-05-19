# METHODOLOGY — Pixel-Level Spectral Analysis of Hypoxia

> Why this analysis is designed the way it is. Preliminary draft — evolves
> with each stage. Companion: [`PIPELINE.md`](./PIPELINE.md) (*what & when*).

## Research question

Across pixels from IR hyperspectral microscopy of FFPE IHC-stained cervical
biopsies, is there a chemically interpretable, **patient-generalizable**
spectral signature that scales with pimonidazole-derived OD (a hypoxia
surrogate)?

Keep front-of-mind:

1. The observation unit is the **pixel**.
2. The unit of statistical replication is the **patient** — never pixel, never core.
3. OD (pimonidazole IHC) is a **surrogate** for hypoxia, not a direct O₂
   measurement — a Limitations point; do not over-claim "hypoxia".

## Cohort & exclusions

The cohort is 25 patients. Pre-registered exclusions remove 2 patients (OD
annotation/alignment quality not validated) and 2 cores (FFPE/scan spatial
artifacts). Exact IDs and reasons live in `_lib/constants.py` and are restated
in every figure caption. Pixel-level QC (EMSC thresholds + non-zero-spectrum
filter) is applied in addition.

## Preprocessing

A single preprocessing build is frozen for the main analysis; other builds are
sensitivity supplements. The build is selected per stage via
`config.yaml::dataset` and registered in `_lib/datasets.py`. Spatial
downsampling (avg-pool) is applied in every pixel-level analysis; the headline
scale is ds=4 (regional-hypoxia rationale), with other factors as sensitivity.

## Confounds to control

| Confound | Why it matters |
|---|---|
| **Patient skew** | OD distribution differs hugely across patients; "signal" can become a patient-ID classifier |
| **OD imbalance** | Strongly right-skewed; linear methods over-weight the long tail |
| **Pattern heterogeneity** | focal / heterogeneous / diffuse spatial patterns may carry different chemistry |

## Design — two orthogonal axes

### Levels of confound control

| Level | Confounds held fixed | Question |
|---|---|---|
| **L1** within-core paired | patient, FFPE block, IHC batch, scan | High vs low pixels differ within one tissue piece? |
| **L2** within-patient cross-core | patient | Is the contrast stable across that patient's cores? |
| **L3** cross-patient (GroupKFold by patient) | none | Does it generalize to held-out patients? |

A defensible paper needs **L3 to work** with **L1 consistent** in direction.

### Statistical tracks

- **Track A — binary contrast.** OD < 0.05 vs OD ≥ 0.25; per-band AUC, LDA /
  LogReg. Only some patients carry both classes → hypothesis-generating.
- **Track B — continuous regression (PRIMARY).** Continuous OD as target, all
  patients; per-band Spearman ρ, PLSR. Per-patient mean-centring for confound
  control.

## Key methodological choices

- **Per-band z-score before PCA / LogReg.** The amide-I band dominates by
  *scale*, not *information*; z-scoring removes that artifact. The un-z-scored
  view is reported too, for transparency.
- **Replication unit is the patient.** GroupKFold by patient, patient-bootstrap
  CIs, patient-permutation nulls. Never pool pixels for inference.
- Every headline result is reported **pooled** and **stratified by spatial
  pattern**.

## Validation (non-optional — validates the primary analysis)

- Patient-permutation null + within-patient OD-shuffle null.
- Patient-bootstrap CIs on effect sizes.
- BH-FDR across bands for per-band tests.
- Threshold and preprocessing sensitivity grids.

## Claim hierarchy (write the abstract bottom-up)

- **Primary** — specific bands robustly associated with OD across patients
  (Track B + permutation + bootstrap).
- **Secondary** — the association is consistent across L1/L2/L3, and invariant
  across spatial hypoxia patterns.
- **Discussion-only** — mechanistic interpretation: cite literature, do not
  claim mechanism from our data.

## Reporting standards

- No p-value without an effect size + CI.
- No pooled-pixel AUC — always GroupKFold by patient.
- Bands in cm⁻¹, never indices.
- Exclusions and preprocessing build named in every figure caption.
- Random seeds fixed and recorded.
