"""Dataset registry — single place to declare available preprocessing builds.

Each entry maps a short name (e.g. `"trial3"`) to the four files we need:
the HS cube directory, the master manifest, the wavenumber file, and the
preprocessing metadata JSON.

Per-stage `config.yaml` should set `dataset: <name>`; `run.py` /
`interactive.py` then resolves via `get_dataset(<name>)` so changing the
backing build is a one-line YAML edit.

To add a new build (e.g. trial2 sensitivity run), append an entry to the
`DATASETS` dict below.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetSpec:
    hs_dir: Path
    manifest: Path
    wavenumbers: Path
    meta: Path | None = None


_BASE = Path("/home/m13672hz/Documents/temp project code/PIMO")

DATASETS: dict[str, DatasetSpec] = {
    "trial3": DatasetSpec(
        hs_dir=_BASE / "total_data_trial3",
        manifest=_BASE / "total_data_trial3" / "trial3_master.xlsx",
        wavenumbers=_BASE / "total_data_trial3" / "wavenumbers.npy",
        meta=_BASE / "total_data_trial3" / "preprocessing_meta.json",
    ),
    # ── Add other builds here when needed, e.g.:
    # "trial2": DatasetSpec(
    #     hs_dir=_BASE / "total_data_trial2",
    #     manifest=_BASE / "total_data_trial2" / "trial2_master.xlsx",
    #     wavenumbers=_BASE / "total_data_trial2" / "wavenumbers.npy",
    #     meta=_BASE / "total_data_trial2" / "preprocessing_meta.json",
    # ),
    # "trial1": DatasetSpec(...),
    # "raw":    DatasetSpec(...),
}

DEFAULT_DATASET = "trial3"


def get_dataset(name: str | DatasetSpec | None = None) -> DatasetSpec:
    """Resolve a dataset name to its DatasetSpec.

    Accepts a name string, a DatasetSpec passthrough (no-op), or None for
    the default. Raises KeyError on unknown name.
    """
    if isinstance(name, DatasetSpec):
        return name
    key = name if name else DEFAULT_DATASET
    if key not in DATASETS:
        raise KeyError(
            f"Unknown dataset {key!r}. Known: {sorted(DATASETS)}. "
            f"To add one, append to DATASETS in _lib/datasets.py."
        )
    return DATASETS[key]
