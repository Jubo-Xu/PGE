"""The batch sweep driver on a tiny campaign: one sweep file per (cell, analysis,
over-grow), analyses derived from the decoder runs, reruns skip, dry run writes
nothing, a missing over-grow value is skipped."""

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "generate"))
sys.path.insert(0, str(HERE.parent / "analyze"))
import campaign                                         # noqa: E402
import batch_sweep                                      # noqa: E402

MANIFEST = {
    "name": "tiny", "seed": 3,
    "pge": {"backend": "python_sync_hardware", "gap_type": "prior_weight", "over_grow_step": 15,
            "bits_per_step": 4, "quant": None},
    "groups": [
        {"protocol": "surface_code_memory", "decoders": ["pymatching", "pymatching_gap"],
         "points": [{"args": ["--d", "3"], "p": [0.002], "shots": [100]}]},
        {"protocol": "magic_state_cultivation",
         "decoders": ["pymatching", "pymatching_gap",
                      {"decoder": "tesseract", "dem": "raw", "mask": "none", "decode_all": True}],
         "points": [{"args": ["--d1", "3", "--d2", "9", "--rounds", "0"], "p": 0.001,
                     "shots": 100}]},
    ],
}


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("batch_sweep")
    data, runs = root / "data", root / "runs"
    manifest = root / "tiny.json"
    manifest.write_text(json.dumps(MANIFEST))
    # the campaign at two over-grow values (same samples and decoders)
    for k in (5, 15):
        m = json.loads(json.dumps(MANIFEST))
        m["pge"]["over_grow_step"] = k
        mk = root / f"tiny_ogs{k}.json"
        mk.write_text(json.dumps(m))
        campaign.main([str(mk), "--data-root", str(data), "--runs-root", str(runs),
                       "--workers", "1"])
    return manifest, data, runs


def _argv(manifest, data, runs, *extra):
    return [str(manifest), "--data-root", str(data), "--runs-root", str(runs),
            "--workers", "2", *extra]


def _tree(root: pathlib.Path) -> dict[str, float]:
    return {str(p.relative_to(root)): p.stat().st_mtime for p in root.rglob("*")
            if p.is_file() and p.parent.name != "campaigns"}


def _stems(runs, proto, cell, key="s3_n100"):
    return sorted(p.stem for p in (runs / proto / cell / "sweep" / key).glob("*.json"))


def test_run_then_skip(roots):
    manifest, data, runs = roots
    batch_sweep.main(_argv(manifest, data, runs, "--ogs", "5,15"))
    assert _stems(runs, "surface_code_memory", "surface_d3r3p0.002") == sorted([
        "A_pymatching__masknone__ogs5", "A_pymatching__masknone__ogs15",
        "A_pymatching_gap__masknone__ogs5", "A_pymatching_gap__masknone__ogs15",
        "C_pymatching_gap__masknone__ogs5", "C_pymatching_gap__masknone__ogs15",
        "ref_pymatching_gap__masknone"])
    assert _stems(runs, "magic_state_cultivation", "cultivation_d3d9r0p0.001") == sorted([
        "A_pymatching__maskfull__ogs5", "A_pymatching__maskfull__ogs15",
        "A_pymatching_gap__maskfull__ogs5", "A_pymatching_gap__maskfull__ogs15",
        "C_pymatching_gap__maskfull__ogs5", "C_pymatching_gap__maskfull__ogs15",
        "ref_pymatching_gap__maskfull",
        "A_tesseract__maskfull__ogs5", "A_tesseract__maskfull__ogs15",
        "B_tesseract__masknone__ogs5", "B_tesseract__masknone__ogs15"])
    log = (runs / "campaigns" / "tiny_sweep.log").read_text()
    assert "18/18 done, 0 failed" in log and "FAILED" not in log

    # contents: the sweep names its runs; B sees every shot, A under full fewer
    cult = runs / "magic_state_cultivation" / "cultivation_d3d9r0p0.001" / "sweep" / "s3_n100"
    b = json.loads((cult / "B_tesseract__masknone__ogs5.json").read_text())
    a = json.loads((cult / "A_tesseract__maskfull__ogs5.json").read_text())
    assert b["mask"] == "none" and b["n_candidates"] == 100
    assert a["mask"] == "full" and a["n_candidates"] < 100
    assert b["pge_run"].endswith("ogs5_bps4__float") and b["tier2"] is None
    c = json.loads((cult / "C_pymatching_gap__maskfull__ogs15.json").read_text())
    assert c["tier2"] is not None and c["pge_run"].endswith("ogs15_bps4__float")
    ref = json.loads((cult / "ref_pymatching_gap__maskfull.json").read_text())
    assert ref["pge_run"] is None and ref["score_run"].startswith("gap_pymatching_gap")

    before = _tree(runs)
    batch_sweep.main(_argv(manifest, data, runs, "--ogs", "5,15"))
    assert _tree(runs) == before
    assert "0 to run, 18 exist" in (runs / "campaigns" / "tiny_sweep.log").read_text()


def test_missing_ogs_and_dry_run(roots):
    manifest, data, runs = roots
    before = _tree(runs)
    batch_sweep.main(_argv(manifest, data, runs, "--ogs", "15,20", "--dry-run"))
    log = (runs / "campaigns" / "tiny_sweep.log").read_text()
    assert log.count("no PGE run for ogs 20, skipped") == 2
    assert "0 to run" in log.splitlines()[-1]       # ogs 15 exists, ogs 20 has no run
    assert _tree(runs) == before


def test_only_and_force(roots):
    manifest, data, runs = roots
    before = _tree(runs)
    batch_sweep.main(_argv(manifest, data, runs, "--ogs", "5", "--only", "surface", "--force"))
    after = _tree(runs)
    changed = {k for k in after if after[k] != before.get(k)}
    assert changed == {k for k in after if "surface_d3r3p0.002/sweep" in k and "ogs5" in k} | {
        k for k in after if "surface_d3r3p0.002/sweep" in k and k.endswith("ref_pymatching_gap__masknone.json")}
