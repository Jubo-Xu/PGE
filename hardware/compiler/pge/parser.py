"""parser.py - turn a stim circuit or DEM into the structures the PGE compiler needs.

The DEM is always flattened.  Faults mirror ``pge_jit.parity_matrix_construct_jit.
ParityCheckMatricesJIT.from_DEM`` fault for fault: one fault per ``error``
instruction (separators ignored, no decomposition), a fault's detectors form
a set, faults touching no detector are kept so fault indices equal the DEM's
error order.

``time_round[d]`` = the round at which detector d becomes available.  Sources:
  dem-coords      rank of the DEM's coords[2] among the rounds that hold
                  detectors (``round_index_from_DEM``, the one rule for models,
                  compiler and hardware); the default
  control-system  det-time at which the control-system compiler's root board
                  emits the detector (its ``global_index.json``); wins when
                  given, the DEM rounds are then kept only to report drift
"""

from __future__ import annotations

import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import stim

# The round rule lives beside the golden model, not the compiler.
_PGE_JIT = Path(__file__).resolve().parents[3] / "algorithms" / "pge_jit"
if str(_PGE_JIT) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT))

from parity_matrix_construct_jit import (   # noqa: E402
    _T_COORD_INDEX, _T_LOGICAL_SENTINEL, round_index_from_DEM)


@dataclass
class ParsedCircuit:
    """Everything the later compiler stages read off the circuit."""

    source: str                       # path the DEM came from
    n_det: int
    n_fault: int
    n_obs: int

    # Adjacency, both directions sorted ascending (reproducible tables).
    fault_to_checks: list[list[int]]
    check_to_faults: list[list[int]]

    # Per fault.
    L_bits: list[int]                 # bit l set iff the fault flips observable l
    prob: list[float]
    prior_weight: list[float]         # log((1-p)/p); +inf for p outside (0,1)

    # Per detector.
    time_round: list[int]
    time_round_source: str            # 'dem-coords' | 'control-system'
    time_round_check: Optional[dict] = None   # compare_time_rounds() result when both sources exist

    max_fault_degree: int = 0
    max_check_degree: int = 0
    total_rounds: int = 0

    n_logical_check_nodes: int = 0    # logical-check sentinel detectors; the v1 engine allows none

    def stats(self) -> dict:
        return {
            "source":              self.source,
            "n_det":               self.n_det,
            "n_fault":             self.n_fault,
            "n_obs":               self.n_obs,
            "max_fault_degree":    self.max_fault_degree,
            "max_check_degree":    self.max_check_degree,
            "total_rounds":        self.total_rounds,
            "time_round_source":   self.time_round_source,
            "time_round_check":    self.time_round_check,
            "n_logical_check_nodes": self.n_logical_check_nodes,
        }


def compare_time_rounds(dem_rounds: list[int],
                        cs_rounds: list[int]) -> dict:
    """Describe how the DEM's logical rounds map onto control-system det-times.

      one_to_one   no logical round is split across several det-times
      monotone     the map never reorders rounds
    Both = a pure relabelling, under which the PGE behaves identically (it
    only compares rounds and groups detectors by them).  Neither failing is an
    error: the control-system schedule is the physical truth, but DEM-based
    testing then no longer predicts the deployed behaviour.
    """
    mapping: dict[int, set[int]] = {}
    for a, b in zip(dem_rounds, cs_rounds):
        mapping.setdefault(a, set()).add(b)

    keys = sorted(mapping)
    one_to_one = all(len(v) == 1 for v in mapping.values())
    monotone = all(min(mapping[a]) <= min(mapping[b])
                   for a, b in zip(keys, keys[1:]))

    return {
        "one_to_one": one_to_one,
        "monotone":   monotone,
        "n_shifted":  sum(1 for a, b in zip(dem_rounds, cs_rounds) if a != b),
        "pure_relabelling": one_to_one and monotone,
        "map": {int(k): sorted(int(x) for x in mapping[k]) for k in keys},
    }


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
def load_dem(path) -> stim.DetectorErrorModel:
    """Load a flattened DEM from a ``.dem`` file or a ``.stim`` circuit."""
    path = Path(path)
    if path.suffix == ".stim":
        circuit = stim.Circuit.from_file(str(path))
        dem = circuit.detector_error_model(
            flatten_loops=True, ignore_decomposition_failures=True)
    elif path.suffix == ".dem":
        dem = stim.DetectorErrorModel.from_file(str(path))
    else:
        raise ValueError(
            f"unrecognised input {path.name!r}; expected a .stim circuit or "
            f"a .dem detector error model"
        )
    return dem.flattened()


# --------------------------------------------------------------------------- #
# time_round sources
# --------------------------------------------------------------------------- #
def time_round_from_dem(dem: stim.DetectorErrorModel) -> tuple[list[int], int]:
    """Per-detector dense round from the DEM's coord[2] (``round_index_from_DEM``:
    rank among the rounds holding detectors; no time coordinate -> round 0),
    plus the round count (at least 1)."""
    time_round, total_rounds = round_index_from_DEM(dem)
    return [int(t) for t in time_round], max(total_rounds, 1)


def time_round_from_control_system(results_dir, n_det: int
                                   ) -> tuple[list[int], int]:
    """Per-detector arrival round from the root board's ``global_index.json``
    (one row per det-time holding the stim detector index per output line,
    ``sentinel`` = idle): the round is the row the detector appears in."""
    results_dir = Path(results_dir)
    matches = sorted(results_dir.glob("board*/json/global_index.json"))
    if not matches:
        raise ValueError(
            f"no board*/json/global_index.json under {results_dir}; is this a "
            f"control-system compiler results directory?"
        )
    if len(matches) > 1:
        raise ValueError(
            f"expected exactly one global_index.json (the root board), found "
            f"{len(matches)} under {results_dir}"
        )

    with open(matches[0]) as f:
        data = json.load(f)
    sentinel = int(data["sentinel"])
    rows = data["rows"]

    time_round: list[Optional[int]] = [None] * n_det
    for t, row in enumerate(rows):
        for value in row:
            if value == sentinel:
                continue
            if value >= n_det:
                # wait-round placeholders, not detectors of this DEM
                continue
            if time_round[value] is None:
                time_round[value] = t

    missing = [d for d, t in enumerate(time_round) if t is None]
    if missing:
        raise ValueError(
            f"{len(missing)} detectors never appear in the control system's "
            f"global_index (first few: {missing[:8]}); the DEM and the "
            f"control-system compile do not describe the same circuit"
        )
    resolved = [int(t) for t in time_round]        # type: ignore[arg-type]
    return resolved, len(rows)


# --------------------------------------------------------------------------- #
# main entry point
# --------------------------------------------------------------------------- #
def parse(path, control_system_results=None) -> ParsedCircuit:
    """Parse a circuit / DEM into a :class:`ParsedCircuit`; with
    ``control_system_results`` (a control-system compiler results directory)
    time_round comes from there and the DEM rounds only feed the check."""
    dem = load_dem(path)
    n_det = dem.num_detectors
    n_obs = dem.num_observables

    # ---- faults -------------------------------------------------------
    fault_to_checks: list[list[int]] = []
    L_bits: list[int] = []
    prob: list[float] = []

    for inst in dem:
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]

        det_set: set[int] = set()
        obs_mask = 0
        for t in inst.targets_copy():
            if t.is_separator():
                continue
            if t.is_relative_detector_id():
                det_set.add(int(t.val))
            elif t.is_logical_observable_id():
                obs_mask |= 1 << int(t.val)

        fault_to_checks.append(sorted(det_set))
        L_bits.append(obs_mask)
        prob.append(float(p))

    n_fault = len(fault_to_checks)

    prior_weight = [
        math.log((1.0 - p) / p) if 0.0 < p < 1.0 else math.inf
        for p in prob
    ]

    # ---- transpose ----------------------------------------------------
    check_to_faults: list[list[int]] = [[] for _ in range(n_det)]
    for j, checks in enumerate(fault_to_checks):
        for c in checks:
            check_to_faults[c].append(j)

    max_fault_degree = max((len(c) for c in fault_to_checks), default=0)
    max_check_degree = max((len(f) for f in check_to_faults), default=0)

    # ---- rounds -------------------------------------------------------
    dem_rounds, dem_total = time_round_from_dem(dem)
    if control_system_results is None:
        time_round, total_rounds = dem_rounds, dem_total
        source = "dem-coords"
        check = None
    else:
        time_round, total_rounds = time_round_from_control_system(
            control_system_results, n_det)
        source = "control-system"
        check = compare_time_rounds(dem_rounds, time_round)

    n_lcn = sum(
        1 for c in dem.get_detector_coordinates().values()
        if len(c) > _T_COORD_INDEX and c[_T_COORD_INDEX] == _T_LOGICAL_SENTINEL
    )

    return ParsedCircuit(
        source=str(path),
        n_det=n_det,
        n_fault=n_fault,
        n_obs=n_obs,
        fault_to_checks=fault_to_checks,
        check_to_faults=check_to_faults,
        L_bits=L_bits,
        prob=prob,
        prior_weight=prior_weight,
        time_round=time_round,
        time_round_source=source,
        time_round_check=check,
        max_fault_degree=max_fault_degree,
        max_check_degree=max_check_degree,
        total_rounds=total_rounds,
        n_logical_check_nodes=n_lcn,
    )
