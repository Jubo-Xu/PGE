"""Tests for protocols/fold_surface_cultivation/{generate,postselect}.py."""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import pytest
import stim

REPO = pathlib.Path(__file__).resolve().parents[2]
FOLD = REPO / "protocols" / "fold_surface_cultivation"
sys.path.insert(0, str(REPO / "protocols"))
sys.path.insert(0, str(REPO / "algorithms"))
import common                                                        # noqa: E402
from pge_jit.parity_matrix_construct_jit import round_index_from_DEM  # noqa: E402


def _load(name: str, path: pathlib.Path):
    """Load a protocol script under a unique module name (other tests import bare ``generate``)."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fold = _load("fold_generate", FOLD / "generate.py")
postselect = _load("fold_postselect", FOLD / "postselect.py")

# f -> (detectors, faults, rounds, postselected detectors)
COUNTS = {3: (325, 4633, 8, 26), 5: (881, 15151, 16, 78)}


def _errors(dem: stim.DetectorErrorModel) -> list[str]:
    return [str(e) for e in dem.flattened() if e.type == "error"]


@pytest.mark.parametrize("f", sorted(COUNTS))
def test_import_counts_rounds_and_dem(f):
    a = fold.parse_args(["--f", str(f)])
    circuit = fold.build(a)
    dem = common.make_dem(circuit)
    n_det, n_err, rounds, _ = COUNTS[f]
    assert (dem.num_detectors, dem.num_errors, dem.num_observables) == (n_det, n_err, 1)
    assert fold.default_name(a) == f"fold_f{f}p0.001"

    coords = circuit.get_detector_coordinates()
    assert len(coords) == n_det and all(len(c) >= 3 for c in coords.values())
    times = sorted({c[2] for c in coords.values()})
    assert times == [float(r) for r in range(rounds)]          # dense integer rounds
    assert round_index_from_DEM(dem)[1] == rounds
    assert max(coords.values(), key=lambda c: c[2])[2] == rounds - 1

    # Only coordinates changed: the fault list equals the source file's.
    source = stim.Circuit.from_file(str(fold.source_path(f)))
    assert _errors(dem) == _errors(common.make_dem(source))
    # The stored instance is what generate.py produces.
    stored = stim.Circuit.from_file(str(FOLD / "stim_circuit" / f"fold_f{f}p0.001.stim"))
    assert stored == circuit.flattened()


@pytest.mark.parametrize("f", sorted(COUNTS))
def test_rounds_follow_measurement_order(f):
    """Every detector's round is ordered like the tick of its last measurement."""
    circuit = fold.build(fold.parse_args(["--f", str(f)]))
    tick, n_meas, meas_tick, last = 0, 0, [], {}
    for inst in circuit.flattened():
        if inst.name == "TICK":
            tick += 1
        elif inst.name in fold._MEAS:
            k = fold._n_meas(inst)
            meas_tick += [tick] * k
            n_meas += k
        elif inst.name == "DETECTOR":
            det = len(last)
            last[det] = max(meas_tick[n_meas + t.value] for t in inst.targets_copy())
    coords = circuit.get_detector_coordinates()
    by_round = {}
    for det, c in coords.items():
        by_round.setdefault(c[2], []).append(last[det])
    ends = [max(v) for _, v in sorted(by_round.items())]
    assert ends == sorted(ends)


@pytest.mark.parametrize("f", sorted(COUNTS))
def test_postselect_mask(f, tmp_path):
    circuit = stim.Circuit.from_file(str(FOLD / "stim_circuit" / f"fold_f{f}p0.001.stim"))
    dem = stim.DetectorErrorModel.from_file(str(FOLD / "stim_dem" / f"fold_f{f}p0.001.dem"))
    path = postselect.write(circuit, dem, tmp_path)
    doc = json.loads(path.read_text())
    mask = doc["masks"]["protocol"]["detectors"]
    assert len(mask) == COUNTS[f][3] and doc["dems"] == {}
    # Same set as the published rule on the raw file (no coordinates = postselected).
    raw = stim.Circuit.from_file(str(fold.source_path(f))).get_detector_coordinates()
    assert mask == sorted(d for d in range(len(raw)) if postselect.postselected(raw[d]))
    # Every synthetic-coordinate detector is in the mask; readout detectors are not.
    coords = circuit.get_detector_coordinates()
    assert all(d in set(mask) for d, c in coords.items() if c[0] == -1.0)
    last_round = max(c[2] for c in coords.values())
    assert not any(c[2] == last_round for d, c in coords.items() if d in set(mask))


def test_only_stored_p():
    with pytest.raises(SystemExit):
        fold.parse_args(["--f", "3", "--p", "0.002"])
