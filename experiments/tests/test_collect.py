"""The collector on the batch-sweep fixture: every table has the expected rows, the
case A strict row equals the sweep's strict row, case C equals a brute-force
computation from the runs, case B carries the mask points once per cell."""

import csv
import json
import pathlib
import sys

import numpy as np
import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "generate"))
sys.path.insert(0, str(HERE.parent / "analyze"))
from lib.decoders import DecodeRun                      # noqa: E402
from lib.pge_runner import PGERun                       # noqa: E402
import campaign                                         # noqa: E402
import batch_sweep                                      # noqa: E402
import collect                                          # noqa: E402
from test_batch_sweep import MANIFEST                   # noqa: E402


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    root = tmp_path_factory.mktemp("collect")
    data, runs, out = root / "data", root / "runs", root / "tables"
    manifest = root / "tiny.json"
    manifest.write_text(json.dumps(MANIFEST))
    for k in (5, 15):
        m = json.loads(json.dumps(MANIFEST))
        m["pge"]["over_grow_step"] = k
        mk = root / f"tiny_ogs{k}.json"
        mk.write_text(json.dumps(m))
        campaign.main([str(mk), "--data-root", str(data), "--runs-root", str(runs), "--workers", "1"])
    batch_sweep.main([str(manifest), "--data-root", str(data), "--runs-root", str(runs),
                      "--workers", "2", "--ogs", "5,15"])
    collect.main(["--data-root", str(data), "--runs-root", str(runs), "--out", str(out),
                  "--targets", "0.9,0.5", "--curve-points", "5"])
    read = lambda name: list(csv.DictReader(open(out / f"{name}.csv")))
    return {n: read(n) for n in ("cells", "case_a", "case_a_cells", "ref_curves", "pge_curves",
                                 "case_b", "case_c", "cost")}, runs, out


def test_shapes(tables):
    t, runs, out = tables
    assert [(r["cell"], r["family"], r["d"], r["d1"], r["p"], r["ogs"]) for r in t["cells"]] == [
        ("cultivation_d3d9r0p0.001", "cultivation", "9", "3", "0.001", "5;15"),
        ("surface_d3r3p0.002", "surface", "3", "", "0.002", "5;15")]
    # A rows: surface pymatching + pymatching_gap, cultivation pymatching + pymatching_gap + tesseract(full)
    a = t["case_a"]
    assert len(a) == (2 + 3) * 2
    assert all(r["case"] == "A" for r in a)
    assert {r["mask"] for r in a if r["cell"].startswith("cult")} == {"full"}
    assert t["case_a_cells"] == []                       # one observable everywhere
    assert {r["decoder"] for r in t["ref_curves"]} == {"pymatching_gap"}
    assert len(t["case_b"]) == 1 + 3 + 2                 # jit, 3 masks, pge_strict x 2 ogs
    assert len(t["case_c"]) == 2 * 2 * 2                 # 2 cells x 2 ogs x 2 targets
    assert len(t["cost"]) == 2 * 2
    assert (out / "README.md").exists()
    curves = t["pge_curves"]
    assert len(curves) <= (10 + 2) * 5 and {r["case"] for r in curves} == {"A", "B"}


def test_case_a_matches_sweep(tables):
    t, runs, _ = tables
    r = [x for x in t["case_a"] if x["cell"] == "surface_d3r3p0.002" and x["decoder"] == "pymatching"
         and x["ogs"] == "15"][0]
    sweep = json.loads((runs / "surface_code_memory" / "surface_d3r3p0.002" / "sweep" / "s3_n100"
                        / "A_pymatching__masknone__ogs15.json").read_text())
    rows = sweep["block_shots"]
    strict = min(rows, key=lambda q: q["accepted"])
    base = max(rows, key=lambda q: q["accepted"])
    assert int(r["strict_accepted"]) == strict["accepted"] and int(r["strict_errors"]) == strict["errors"]
    assert int(r["base_accepted"]) == 100 and int(r["base_errors"]) == base["errors"]
    assert r["ref_decoder"] == "pymatching_gap" and int(r["ref_accepted"]) >= strict["accepted"]


def test_case_b_rows(tables):
    t, _, _ = tables
    b = t["case_b"]
    rules = sorted(r["rule"] for r in b)
    assert rules == ["jit", "mask_full", "mask_matcher_hidden", "mask_protocol", "pge_strict", "pge_strict"]
    jit = [r for r in b if r["rule"] == "jit"][0]
    assert float(jit["keep"]) == 1.0 and int(jit["accepted"]) == 100
    for r in b:
        if r["rule"] != "jit":
            assert int(r["accepted"]) <= 100 and (r["ogs"] == "" or r["rule"] == "pge_strict")


def test_case_c_brute_force(tables):
    t, runs, _ = tables
    base = runs / "surface_code_memory" / "surface_d3r3p0.002"
    dec = DecodeRun(base / "decode" / "pymatching_gap__demraw__masknone__s3")
    pge = PGERun(base / "pge" / "python_sync_hardware__prior_weight_min__ogs5_bps4__float__s3")
    err = dec.error.any(axis=1)
    soft = dec.soft.astype(np.float64)
    passed = np.isinf(pge.final_gap)
    for r in [x for x in t["case_c"] if x["cell"] == "surface_d3r3p0.002" and x["ogs"] == "5"]:
        tgt = float(r["target"])
        k = int(np.ceil(tgt * 100 - 1e-9))
        t2 = np.sort(soft)[::-1][k - 1]
        acc0 = soft >= t2
        assert int(r["gap_accepted"]) == acc0.sum() and int(r["gap_errors"]) == err[acc0].sum()
        assert int(r["early_rejected"]) == (~passed).sum()
        same = acc0 & passed
        assert int(r["same_thr_accepted"]) == same.sum() and int(r["same_thr_errors"]) == err[same].sum()
        if r["matched_reachable"] == "True":
            tm = np.sort(soft[passed])[::-1][acc0.sum() - 1]
            m = passed & (soft >= tm)
            assert int(r["matched_accepted"]) == m.sum() and int(r["matched_errors"]) == err[m].sum()
        else:
            assert passed.sum() < acc0.sum()


def test_cost(tables):
    t, runs, _ = tables
    for r in t["cost"]:
        assert int(r["shots"]) == 100 and float(r["core_seconds_per_shot"]) > 0
        assert 0 <= float(r["flagged_fraction"]) <= 1
