"""pge - Prior Gap Estimator: clustering-based gap estimation on a detector error model.

The computation lives in the C++ extension ``pge._core``; this package adds the
Python side (loading a stim DEM, numpy in and out).  Typical use::

    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4)   # quant=(4, 8, 16, 16) = hardware fixed point
    res = est.decode_batch(dets)                               # dets: (shots, n_det) bool or stim b8
    res.gap, res.gap_per_obs, res.logical_error
"""

from __future__ import annotations

import os
from typing import Any

from ._core import Model, Quant

__all__ = ["Model", "Quant", "PGE", "BatchResult", "NullVectors", "ScheduleResult", "Stream", "StreamStatus", "ThreadedStream",
           "load_model", "pack_detectors", "__version__"]
__version__ = "0.1.0.dev0"


def _dem_text(dem: Any) -> str:
    """Return the text of a DEM given as stim object, path or text."""
    if hasattr(dem, "flattened"):          # stim.DetectorErrorModel
        return str(dem.flattened())
    if isinstance(dem, (str, os.PathLike)):
        s = os.fspath(dem)
        if "\n" not in s and os.path.exists(s):
            with open(s) as f:
                return f.read()
        return s
    raise TypeError(f"dem must be a stim.DetectorErrorModel, a path or DEM text, got {type(dem).__name__}")


def load_model(dem: Any, quant: Quant | tuple | None = None, *, decompose: bool = False,
               cluster_weights: str = "real") -> Model:
    """Parse a detector error model into a :class:`Model`.

    dem: ``stim.DetectorErrorModel`` (flattened here), a ``.dem`` path or DEM text.
    quant: None / ``Quant.float64()`` for float; a ``Quant`` or a tuple
        ``(frac_bits, weight_bits[, gap_bits[, vw_bits]])`` for fixed point ((4, 8, 16, 16) = hardware).
    decompose: split mechanisms at ``^`` into separate faults (default: one fault per mechanism).
    cluster_weights: ``"real"`` grows by the fault weights, ``"ones"`` by unit weights (gaps unaffected).
    """
    if quant is None:
        q = Quant.float64()
    elif isinstance(quant, Quant):
        q = quant
    else:
        q = Quant.fixed(*quant)
    return Model.from_dem_text(_dem_text(dem), q, decompose, cluster_weights)


from .estimator import PGE, BatchResult, NullVectors, ScheduleResult, Stream, StreamStatus, ThreadedStream, pack_detectors  # noqa: E402
