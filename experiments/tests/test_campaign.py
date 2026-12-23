"""The campaign driver on a tiny manifest: creates every step, skips what exists,
dry-run touches nothing, bad manifests are refused."""

import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "generate"))
from lib.instance import Instance                       # noqa: E402
import campaign                                         # noqa: E402

MANIFEST = {
    "name": "tiny", "seed": 3,
    "pge": {"backend": "python_sync_hardware", "gap_type": "prior_weight", "over_grow_step": 15,
            "bits_per_step": 4, "quant": None},
    "groups": [
        {"protocol": "surface_code_memory", "decoders": ["pymatching", "pymatching_gap"],
         "points": [{"args": ["--d", "3"], "p": [0.001, 0.002], "shots": [150, 100]}]},
        {"protocol": "magic_state_cultivation",
         "decoders": ["pymatching",
                      {"decoder": "tesseract", "dem": "raw", "mask": "none", "decode_all": True}],
         "points": [{"args": ["--d1", "3", "--d2", "9", "--rounds", "0"], "p": 0.001,
                     "shots": 100}]},
    ],
}


@pytest.fixture(scope="module")
def roots(tmp_path_factory):
    root = tmp_path_factory.mktemp("campaign")
    data, runs = root / "data", root / "runs"
    manifest = root / "tiny.json"
    manifest.write_text(json.dumps(MANIFEST))
    return manifest, data, runs


def _argv(manifest, data, runs, *extra):
    return [str(manifest), "--data-root", str(data), "--runs-root", str(runs),
            "--workers", "1", *extra]


def _tree(root: pathlib.Path) -> dict[str, float]:
    """Files under root (the campaign log excluded) with their mtimes."""
    return {str(p.relative_to(root)): p.stat().st_mtime for p in root.rglob("*")
            if p.is_file() and p.parent.name != "campaigns"}


def test_expand():
    jobs = campaign.expand(MANIFEST)
    assert [(j["protocol"], j["args"][-1], j["shots"]) for j in jobs] == [
        ("surface_code_memory", "0.001", 150), ("surface_code_memory", "0.002", 100),
        ("magic_state_cultivation", "0.001", 100)]
    assert [c.decoder for c in jobs[2]["decoders"]] == ["pymatching", "tesseract"]
    assert jobs[2]["decoders"][1].decode_all and jobs[2]["decoders"][1].mask == "none"
    bad = json.loads(json.dumps(MANIFEST))
    bad["groups"][0]["points"][0]["shots"] = [1, 2, 3]
    with pytest.raises(ValueError, match="shots must match p"):
        campaign.expand(bad)


def test_run_then_skip(roots):
    manifest, data, runs = roots
    campaign.main(_argv(manifest, data, runs))
    for name, shots in (("surface_d3r3p0.001", 150), ("surface_d3r3p0.002", 100)):
        inst = Instance.load(name, data)
        base = runs / "surface_code_memory" / name
        assert (base / "samples" / "s3" / "chunk0.npz").exists()
        assert (base / "samples" / "s3" / "meta.json").exists()
        assert len(list((base / "pge").iterdir())) == 1
        assert sorted(p.name.split("__")[0] for p in (base / "decode").iterdir()) == [
            "pymatching", "pymatching_gap"]
        assert inst.meta["generate"]["args"][-1] == name.split("p")[-1]
    cult = runs / "magic_state_cultivation" / "cultivation_d3d9r0p0.001" / "decode"
    names = sorted(p.name for p in cult.iterdir())
    assert names == ["pymatching__demmatchable__maskfull__s3",
                     "tesseract__demraw__masknone__all__s3"]
    log = (runs / "campaigns" / "tiny.log").read_text()
    assert log.count(" done (") == 2 * 3 + 3 and "FAILED" not in log
    assert log.count("instance created") == 3

    before = _tree(runs)
    campaign.main(_argv(manifest, data, runs))
    log = (runs / "campaigns" / "tiny.log").read_text()
    assert log.count("exists, skipped") == 9        # 3 jobs x (pge + 2 decoders)
    assert _tree(runs) == before                    # nothing rewritten


def test_dry_run_creates_nothing(roots):
    manifest, data, runs = roots
    m2 = json.loads(manifest.read_text())
    m2["name"] = "tiny_dry"
    m2["groups"][0]["points"][0]["p"] = [0.003]
    m2["groups"][0]["points"][0]["shots"] = [300]
    m2["groups"] = m2["groups"][:1]
    dry = manifest.with_name("dry.json")
    dry.write_text(json.dumps(m2))
    before_runs, before_data = _tree(runs), _tree(data)
    campaign.main(_argv(dry, data, runs, "--dry-run"))
    log = (runs / "campaigns" / "tiny_dry.log").read_text()
    assert log.count("instance pending") == 1               # new p: nothing known yet
    assert _tree(runs) == before_runs
    assert _tree(data) == before_data

    # an existing instance whose stream (150 per chunk) is too short: sample pending, nothing created
    m2["groups"][0]["points"][0]["p"] = [0.001]
    dry.write_text(json.dumps(m2))
    campaign.main(_argv(dry, data, runs, "--dry-run"))
    log = (runs / "campaigns" / "tiny_dry.log").read_text()
    assert "surface_d3r3p0.001: sample s3_n300 pending" in log
    assert _tree(runs) == before_runs

    # everything present: every step reported as existing
    m2["groups"][0]["points"][0]["shots"] = [150]
    dry.write_text(json.dumps(m2))
    campaign.main(_argv(dry, data, runs, "--dry-run"))
    log = (runs / "campaigns" / "tiny_dry.log").read_text()
    assert log.count("exists, skipped") == 3 and "sample s3_n150 exists" in log


def test_only_filter(roots):
    manifest, data, runs = roots
    campaign.main(_argv(manifest, data, runs, "--only", "cultivation"))
    log = (runs / "campaigns" / "tiny.log").read_text().splitlines()
    last = [l for l in log if "campaign tiny:" in l][-1]
    assert "1/1 jobs complete" in last


def test_instance_exist_ok(roots):
    _, data, _ = roots
    inst = Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001"], data,
                           exist_ok=True)
    assert inst.name == "surface_d3r3p0.001"
    with pytest.raises(FileExistsError, match="generated with"):
        Instance.create("surface_code_memory", ["--d", "3", "--rounds", "3", "--p", "0.001"],
                        data, exist_ok=True)
    with pytest.raises(FileExistsError, match="use force"):
        Instance.create("surface_code_memory", ["--d", "3", "--p", "0.001"], data)
