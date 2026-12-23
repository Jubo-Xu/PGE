"""Tests for experiments/generate/run_hw_batch.py on a small surface d3 sample in a
temporary runs root (tables, stream, SystemC and Verilator runs).  Needs the conda env
(CP-SAT, verilator); the SystemC part needs hardware/emulator/build/pge_batch, the RTL
part verilator on PATH, each skipped otherwise."""

from __future__ import annotations

import csv
import json
import os
import pathlib
import shutil
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
sys.path.insert(0, str(REPO / "experiments" / "generate"))
import run_hw_batch                                            # noqa: E402

INSTANCE = "surface_d3r3p0.001"
SHOTS = 30
COMMON = [INSTANCE, "--seed", "7", "--shots", str(SHOTS), "--ogs", "40", "--banks", "8", "--workers", "2"]
HAVE_EMULATOR = run_hw_batch.EMULATOR_BIN.exists()
HAVE_VERILATOR = shutil.which(
    "verilator", path=str(pathlib.Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")) is not None


@pytest.fixture(scope="module")
def runs_root(tmp_path_factory):
    return tmp_path_factory.mktemp("runs")


def _hw(runs_root):
    return runs_root / "surface_code_memory" / INSTANCE / "hw"


def _rows(out):
    with open(out / "shots.csv") as fh:
        return list(csv.DictReader(fh))


def test_schedule_validation(runs_root):
    with pytest.raises(SystemExit):     # 4 rounds -> 3 gaps
        run_hw_batch.main(COMMON + ["--gaps-cycles", "5,5", "--sim", "emulator",
                                    "--runs-root", str(runs_root)])
    with pytest.raises(SystemExit):     # microseconds need the clock
        run_hw_batch.main(COMMON + ["--period-us", "1", "--sim", "emulator",
                                    "--runs-root", str(runs_root)])
    with pytest.raises(SystemExit):
        run_hw_batch.main(COMMON + ["--period-cycles", "5", "--quant", "4,8,16",
                                    "--sim", "emulator", "--runs-root", str(runs_root)])


@pytest.mark.skipif(not HAVE_EMULATOR, reason="emulator not built")
def test_emulator_pipeline(runs_root):
    run_hw_batch.main(COMMON + ["--period-us", "0.1", "--clock-mhz", "200", "--strict",
                                "--sim", "emulator", "--runs-root", str(runs_root)])
    hw = _hw(runs_root)
    tables = hw / "tables" / f"pge_b8_m4_q4.8.16.16_c16__{INSTANCE}"
    stream = hw / "streams" / tables.name / "s7_n30_ogs40"
    out = hw / "batch" / "emulator__b8_q4.8.16.16_c16__ogs40_bps4__p20__s7_n30"
    assert (tables / "manifest.json").exists() and (tables / "flat").is_dir()
    assert not (hw / "tables" / "_staging").exists()
    cfg = json.loads((tables / f"config_pge_b8_m4_q4.8.16.16_c16.json").read_text())
    assert cfg["quant"] == {"frac_bits": 4, "weight_bits": 8, "gap_bits": 16, "vw_bits": 16}
    assert cfg["memory"]["banks"] == 8
    assert cfg["engine"]["max_clusters"] == 16          # auto: ceil16(1.5 x q(1-1e-4) of slots), min 16
    assert (hw.parent / "pge" / "python_sync_global_hardware__binary_min__ogs40_bps4__q4.8.16__s7"
            / "chunk0.npz").exists()                     # the cached golden-model run
    sman = json.loads((stream / "manifest.json").read_text())
    assert sman["n_shots"] == SHOTS and sman["expected"]["over_grow"] == 40
    assert (hw / "samples" / "s7_n30.b8").stat().st_size == SHOTS * 3   # 24 detectors -> 3 bytes
    config = json.loads((out / "config.json").read_text())
    assert config["period_cycles"] == 20 and config["clock_mhz"] == 200 and config["strict"]
    assert config["quant"] == [4, 8, 16, 16] and config["over_grow_step"] == 40
    assert config["clusters"] == 16 and config["clusters_rule"]["slots_max"] <= 16 / 1.5
    assert config["clusters_rule"]["quantile"] == 1e-4
    summ = json.loads((out / "summary.json").read_text())
    rows = _rows(out)
    assert len(rows) == SHOTS == summ["n_shots"]
    assert summ["accepted"] == sum(r["accept"] == "1" for r in rows)
    assert summ["rejected"] == sum(r["reject"] == "1" for r in rows)
    assert summ["verdict_mismatches"] == 0 and summ["round_mismatches"] == 0
    assert summ["stuck"] == 0 and summ["clusters"] == 16
    assert all(r["verdict_match"] == "1" for r in rows)

    # a second call skips every step (nothing rewritten)
    before = {p: p.stat().st_mtime_ns for p in (tables / "manifest.json", stream / "manifest.json",
                                                out / "summary.json", out / "config.json")}
    run_hw_batch.main(COMMON + ["--period-us", "0.1", "--clock-mhz", "200", "--strict",
                                "--sim", "emulator", "--runs-root", str(runs_root)])
    assert {p: p.stat().st_mtime_ns for p in before} == before

    # an explicit gap list is its own run; the model verdicts do not depend on it
    run_hw_batch.main(COMMON + ["--gaps-us", "0.1,0.5,0.1", "--clock-mhz", "200",
                                "--sim", "emulator", "--runs-root", str(runs_root)])
    out2 = hw / "batch" / "emulator__b8_q4.8.16.16_c16__ogs40_bps4__g20-100-20__s7_n30"
    cfg2 = json.loads((out2 / "config.json").read_text())
    assert cfg2["gaps_cycles"] == [20, 100, 20] and cfg2["gaps_us"] == [0.1, 0.5, 0.1]
    rows2 = _rows(out2)
    assert [r["reject"] for r in rows2] == [r["reject"] for r in rows]

    # --first N: the first N shots of the same sample, same per-shot results
    run_hw_batch.main(COMMON + ["--first", "10", "--period-cycles", "20", "--strict",
                                "--sim", "emulator", "--runs-root", str(runs_root)])
    out3 = hw / "batch" / "emulator__b8_q4.8.16.16_c16__ogs40_bps4__p20__s7_n30_first10"
    assert (hw / "streams" / tables.name / "s7_n30_first10_ogs40" / "manifest.json").exists()
    cfg3 = json.loads((out3 / "config.json").read_text())
    assert cfg3["samples"] == "s7_n30" and cfg3["shots"] == 10
    rows3 = _rows(out3)
    assert len(rows3) == 10 and rows3 == rows[:10]


@pytest.mark.skipif(not (HAVE_EMULATOR and HAVE_VERILATOR), reason="emulator or verilator missing")
def test_rtl_matches_emulator(runs_root):
    run_hw_batch.main(COMMON + ["--period-cycles", "20", "--strict", "--sim", "both",
                                "--runs-root", str(runs_root)])
    hw = _hw(runs_root)
    emu = hw / "batch" / "emulator__b8_q4.8.16.16_c16__ogs40_bps4__p20__s7_n30"
    rtl = hw / "batch" / "rtl__b8_q4.8.16.16_c16__ogs40_bps4__p20__s7_n30"
    assert (emu / "shots.csv").read_text() == (rtl / "shots.csv").read_text()
    for out in (emu, rtl):
        assert json.loads((out / "config.json").read_text())["emulator_vs_rtl"]["identical"]
    assert (hw / "vbuild" / f"pge_b8_m4_q4.8.16.16_c16__{INSTANCE}__s7_n30_ogs40" / "sim").exists()


@pytest.mark.skipif(not HAVE_EMULATOR, reason="emulator not built")
def test_forced_small_c_gives_stuck_verdicts(runs_root):
    """--clusters 3: shots needing more slots end as stuck, predicted by the model (strict passes)."""
    run_hw_batch.main(COMMON + ["--clusters", "3", "--period-cycles", "1000", "--strict",
                                "--sim", "emulator", "--runs-root", str(runs_root)])
    hw = _hw(runs_root)
    tables = hw / "tables" / f"pge_b8_m4_q4.8.16.16_c3__{INSTANCE}"
    assert json.loads((tables / "manifest.json").read_text())["engine"]["max_clusters"] == 3
    sman = json.loads((hw / "streams" / tables.name / "s7_n30_ogs40" / "manifest.json").read_text())
    assert sman["expected"]["max_clusters"] == 3 and sman["expected"]["n_stuck"] >= 1
    out = hw / "batch" / "emulator__b8_q4.8.16.16_c3__ogs40_bps4__p1000__s7_n30"
    summ = json.loads((out / "summary.json").read_text())
    assert summ["clusters"] == 3 and summ["stuck"] == sman["expected"]["n_stuck"]
    assert summ["verdict_mismatches"] == 0 and summ["round_mismatches"] == 0
    rows = _rows(out)
    assert all(r["reject"] == "1" and r["verdict_match"] == "1" for r in rows if r["stuck"] == "1")
    assert json.loads((out / "config.json").read_text())["clusters_rule"] is None
