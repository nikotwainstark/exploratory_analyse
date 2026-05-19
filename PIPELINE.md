# PIPELINE — Stage Plan & Record

> The pipeline record: what we plan to do, what has been done, the rationale,
> and what is next. Companion: [`METHODOLOGY.md`](./METHODOLOGY.md) (*why*).

## Stage map

| # | Stage | Level × Track | Status |
|---|---|---|---|
| 01 | preprocessing QC + binary partition | descriptive, Track A view | **done** |
| 02 | descriptive quartile partition | descriptive, Track B view | **done** |
| 03 | within-core paired | L1, Track A + B | **done** |
| 04 | within-patient cross-core | L2, Track A + B | todo |
| 05 | cross-patient binary | L3, Track A | todo |
| 06 | cross-patient continuous ★ **PRIMARY** | L3, Track B | todo |
| 07 | permutation validation (of 06) | — | todo |
| 08 | bootstrap CI (of 06) | — | todo |
| 09 | mixed-effects on priority bands | — | todo |
| 10 | publication figures | — | todo |

★ = primary analysis. Stages 03–05 are supporting evidence; 07–09 validate
Stage 06.

## Dependency

```
01 ─ 02 ─┬─ 03 ─┐
         ├─ 04 ─┤
         ├─ 05 ─┤
         └─ 06 ★┼─ 07 ┐
                ├─ 08 ┼─ 10 figures
                └─ 09 ┘
```

Stage 10 is the only stage allowed to read other stages' `outputs/`.

## Done

### Stage 01 — preprocessing QC + binary partition
Streams every core, applies the pre-registered exclusions, and bins pixels by
the protocol thresholds (OD < 0.05 = neg, OD ≥ 0.25 = high). Emits per-core /
per-patient counts, the OD distribution, spatial envelopes, and
per-(patient, class) mean spectra + descriptive PCA.
*Rationale*: establishes the cohort inventory (Fig 1) and shows whether the
binary contrast is visible before any statistics.

### Stage 02 — descriptive quartile partition
Same machinery, but pixels are binned into data-driven OD quartiles instead of
fixed thresholds. Emits quartile envelopes, per-patient Q1..Q4 mean spectra,
differential (Qk − Q1) views, and descriptive PCA with Q1→Q4 trajectories.
*Rationale*: Fig 2 base — shows chemistry shifting with OD as a graded trend,
motivating continuous Track B over the binary Track A.

Both stages run over a spatial-downsampling grid; ds=4 is the headline scale.

### Stage 03 — within-core paired spectral signature
First confound-controlled test: works inside each core, so patient, FFPE block,
staining batch, scanner session and tissue background are all held fixed. Two
tracks per core — Track A: per-band Cohen d between high (OD ≥ 0.25) and neg
(OD < 0.05) pixels on eligible cores; Track B: per-band Spearman ρ between
spectrum and OD on all valid epithelial pixels. OD caps are now configurable
(`od_neg_cap` / `od_high_floor`; null → constants defaults). Emits
`per_core_trackA_effects.csv`, `per_core_trackB_spearman.csv`, per-band
consistency (Cohen d + Spearman ρ), a reference-band forest plot (per-core
effect averaged over every BAND_ANNOTATIONS range), and representative-core
panels (OD heatmap + masks · mean spectra/diff · class PCA).
*Rationale*: shows the OD-associated signal survives once within-core
confounds are removed, before moving to cross-core / cross-patient levels.

## To do

- **Stages 04–06** — implement the rest of the Level × Track grid. L2 runs both
  tracks in one script (data ingestion identical, only the test swaps); L3
  splits A and B (different CV bookkeeping). Headline build + ds=4, with ds=8
  as sensitivity.
- **Stages 07–09** — validation of the primary analysis (Stage 06):
  permutation nulls, patient-bootstrap CIs, confirmatory mixed-effects on the
  priority bands surfaced by Stage 06.
- **Stage 10** — assemble the publication figures.

### Per-stage one-line spec (04+)

- **04** — per-patient AUC / Spearman + per-patient PCA on band-z-scored
  pixels; cosine similarity of PC1 loadings across patients (universality test).
- **05** — GroupKFold-by-patient LogReg / LDA; per-band AUC with BH-FDR;
  OD-threshold sensitivity grid.
- **06 ★** — GroupKFold-by-patient: per-band Spearman ρ vs OD with BH-FDR;
  PLSR with CV-selected components; priority-band list.
- **07** — patient-permutation + within-patient OD-shuffle nulls for Stage 06.
- **08** — patient-bootstrap CIs on Stage 06 effect sizes.
- **09** — mixed model `OD ~ band + (1|patient) + (1|core)` on priority bands.
- **10** — final figures; only stage allowed to read other stages' outputs.

## Cadence

Implement stage N → run → eyeball outputs → sign off → stage N+1. If a stage
contradicts an earlier finding, pause and revise METHODOLOGY before continuing.
