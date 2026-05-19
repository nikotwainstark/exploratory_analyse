# exploratory_analyse — Pixel-Level Spectral Analysis of Hypoxia

Pixel-level, spectroscopically interpretable analysis of tumour hypoxia in IR
hyperspectral microscopy of cervical biopsies. Intended for journal
publication; independent of the neural-network pipeline at
`../patch_level/code_SSFormer_edited/QCL_patch_level/`.

## Documents

- [`METHODOLOGY.md`](./METHODOLOGY.md) — *why*: research question, study design, rationale.
- [`PIPELINE.md`](./PIPELINE.md) — *what & when*: stage plan, what is done, what is next.

Read both before touching a stage. This is a preliminary-stage project — the
documents evolve as stages are run.

## Layout

```
_lib/                            shared utilities (single source of truth)
stage01_preprocessing_qc/        binary partition (Track A thresholds)
stage02_descriptive_spectra/     quartile partition (data-driven)
stage03+ ...                     planned — see PIPELINE.md
_exploratory_archive/            frozen pre-publication exploration
```

## Stage convention

Each stage folder is self-contained:

```
config.yaml      explicit parameters
run.py           batch entry point
interactive.py   optional cell-by-cell entry (Spyder / Jupyter)
outputs/         all output files
```

`run.py` depends only on `_lib/` + its own `config.yaml`. No stage reads
another stage's `outputs/` (only the final figures stage is allowed to).

## Running

```bash
cd exploratory_analyse
python stage01_preprocessing_qc/run.py
```
