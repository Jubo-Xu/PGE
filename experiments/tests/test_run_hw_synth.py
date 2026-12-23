"""Tests for experiments/generate/run_hw_synth.py: a synthesis bundle of surface d3 in a
temporary runs root and its RTL simulation with Verilator (skipped without verilator)."""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
import run_hw_synth                                            # noqa: E402

INSTANCE = "surface_d3r3p0.001"
SET = f"pge_b8_m4_q4.8.16.16_c16__{INSTANCE}"
HAVE_VERILATOR = shutil.which(
    "verilator", path=str(pathlib.Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")) is not None


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def _args(runs_root, *extra):
    return [INSTANCE, "--seed", "7", "--shots", "60", "--ogs", "40", "--banks", "8", "--workers", "2",
            "--sim-shots", "60", "--behav-shots", "10", "--post-shots", "5",
            "--runs-root", str(runs_root), *extra]


def test_bundle_built(runs_root):
    run_hw_synth.main(_args(runs_root))
    b = runs_root / "synth" / SET
    for rel in ("bundle.json", "top/pge_top.sv", "tcl/synth.tcl", "sim_behav.sh", "sim_post.sh",
                "sim/tb_PGE_batch.sv", "sim/stream_round_word.mem", "sim/stream_expected_reject.mem",
                "mem/fault_to_checks.mem", "mem/available_bank07.mem", "src/PGE.sv", "src/RegFileROM.sv"):
        assert (b / rel).exists(), rel
    assert not (b / "mem" / "available_bank08.mem").exists()      # only the partition's 8 banks
    info = json.loads((b / "bundle.json").read_text())
    assert info["circuit"] == {"source": info["circuit"]["source"], "n_det": 24, "n_fault": 219, "n_obs": 1,
                               "max_fault_degree": 4, "max_check_degree": 48, "total_rounds": 4}
    assert info["geometry"]["BANKS"] == 8 and info["geometry"]["WIDTH"] == 24 and info["geometry"]["C"] == 16
    assert info["part"] == "xcvp1902-vsva6865-2MP-e-S" and info["period_ns"] == 2.0
    assert info["sim"] == {"behav_shots": 10, "post_shots": 5, "period_cycles": 1000, "start_cycles": 20,
                           "over_grow": 40, "m": 4, "model_expected": True, "stream_shots": 60}
    assert info["instance"] == f"surface_code_memory/{INSTANCE}" and info["experiments"]["clusters"] == 16
    top = (b / "top" / "pge_top.sv").read_text()
    assert ".C(16)" in top and '.MEM_DIR("")' in top and "input  logic [23:0] round_bits" in top
    behav = (b / "sim_behav.sh").read_text()
    assert '-generic_top "N_SHOTS=10"' in behav and '-generic_top "STREAM_SHOTS=60"' in behav
    assert '-generic_top "N_SHOTS=5"' in (b / "sim_post.sh").read_text()
    # a second call skips everything
    before = (b / "bundle.json").stat().st_mtime_ns
    run_hw_synth.main(_args(runs_root))
    assert (b / "bundle.json").stat().st_mtime_ns == before


@pytest.mark.skipif(not HAVE_VERILATOR, reason="verilator missing")
def test_bundle_check_matches_model(runs_root):
    run_hw_synth.main(_args(runs_root, "--check"))
    out = runs_root / "synth" / SET / "runs" / "check_verilator"
    summ = json.loads((out / "summary.json").read_text())
    assert summ["n_shots"] == 10 and summ["verdict_mismatches"] == 0 and summ["round_mismatches"] == 0
    assert summ["clusters"] == 16
