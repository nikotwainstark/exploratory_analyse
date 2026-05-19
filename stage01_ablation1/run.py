"""Stage 01 — ablation 1: raised binary thresholds (neg < 0.10, high >= 0.30).

This is NOT a separate pipeline — it reuses `stage01_preprocessing_qc/run.py`
unchanged and only swaps in this folder's `config.yaml` (od_neg_cap /
od_high_floor). It tests whether the Track A binary contrast is sensitive to
the protocol 0.05 / 0.25 cutoffs.

    python run.py        # writes the full Stage-01 output set into ./outputs/
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Import Stage 01's pipeline; its own run.py adds the repo root for `_lib`.
sys.path.insert(0, str(HERE.parent / "stage01_preprocessing_qc"))

from run import main  # noqa: E402  (stage01_preprocessing_qc/run.py)

if __name__ == "__main__":
    main(config_path=HERE / "config.yaml")
