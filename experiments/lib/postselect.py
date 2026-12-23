"""Read an instance's ``postselect.json`` (written by ``protocols/<protocol>/postselect.py``)
and turn a named mask into per-shot reject flags.

    n_detectors   detectors of the instance's raw DEM
    masks         {name: {"detectors": [...], "note": ...}}
    dems          {name: {"file", "n_detectors", "requires_mask", "default_mask"}}

A mask is a shot filter and never changes a DEM; a derived DEM's required mask is
checked by detector inclusion.  Instances without the file use :meth:`Postselect.none`.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

NONE = "none"   # the always-available empty mask


class Postselect:
    def __init__(self, doc: dict, base_dir: pathlib.Path):
        self.base_dir = pathlib.Path(base_dir)
        self.n_detectors = int(doc["n_detectors"])
        self.masks = {k: np.asarray(v["detectors"], dtype=np.int64)
                      for k, v in doc.get("masks", {}).items()}
        self.dems = dict(doc.get("dems", {}))
        for name, idx in self.masks.items():
            if len(idx) and (idx.min() < 0 or idx.max() >= self.n_detectors):
                raise ValueError(f"mask {name!r} indexes outside 0..{self.n_detectors - 1}")

    @classmethod
    def load(cls, path: pathlib.Path) -> "Postselect":
        path = pathlib.Path(path)
        return cls(json.loads(path.read_text()), path.parent)

    @classmethod
    def none(cls, n_detectors: int) -> "Postselect":
        """For instances without postselection: no masks, no derived DEMs."""
        return cls({"n_detectors": n_detectors}, pathlib.Path("."))

    @property
    def mask_names(self) -> list[str]:
        return [NONE, *self.masks]

    def mask(self, name: str | None) -> np.ndarray:
        """Detector indices of a mask; ``None`` or ``"none"`` is the empty mask."""
        if name is None or name == NONE:
            return np.zeros(0, dtype=np.int64)
        if name not in self.masks:
            raise KeyError(f"unknown postselect mask {name!r}; available: {self.mask_names}")
        return self.masks[name]

    def reject_flags(self, dets: np.ndarray, name: str | None) -> np.ndarray:
        """Per-shot bool, True where any masked detector fired; extra columns ignored."""
        if dets.ndim != 2 or dets.shape[1] < self.n_detectors:
            raise ValueError(f"sample shape {dets.shape} does not hold "
                             f"{self.n_detectors} detector columns")
        idx = self.mask(name)
        if len(idx) == 0:
            return np.zeros(dets.shape[0], dtype=bool)
        return dets[:, idx].astype(bool).any(axis=1)

    def dem_path(self, dem_name: str, mask_name: str | None) -> pathlib.Path:
        """File of a derived DEM, after checking that the mask covers the required one."""
        if dem_name not in self.dems:
            raise KeyError(f"unknown derived DEM {dem_name!r}; available: {sorted(self.dems)}")
        entry = self.dems[dem_name]
        required = entry.get("requires_mask")
        if required is not None:
            missing = set(self.mask(required).tolist()) - set(self.mask(mask_name).tolist())
            if missing:
                raise ValueError(
                    f"derived DEM {dem_name!r} requires mask {required!r}; mask "
                    f"{mask_name!r} leaves {len(missing)} of its detectors unmasked")
        return self.base_dir / entry["file"]

    def pad_detectors(self, dets: np.ndarray, dem_name: str) -> np.ndarray:
        """Append the zero columns a derived DEM's extra detectors need."""
        n = int(self.dems[dem_name]["n_detectors"])
        extra = n - dets.shape[1]
        if extra < 0:
            raise ValueError(f"sample has {dets.shape[1]} columns, DEM {dem_name!r} has {n}")
        if extra == 0:
            return dets
        return np.concatenate(
            [dets, np.zeros((dets.shape[0], extra), dtype=dets.dtype)], axis=1)
