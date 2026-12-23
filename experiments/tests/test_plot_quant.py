"""plot_quant: paired strict points, pair cutoff, pairing checks."""
import pathlib
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analyze"))
import plot_quant as pq  # noqa: E402


def test_strict_pair_matches_brute_force():
    rng = np.random.default_rng(5)
    n = 2000
    gap_f = np.where(rng.random(n) < 0.2, rng.random(n) * 50, np.inf)
    gap_q = gap_f.copy()
    flip = rng.random(n) < 0.05
    gap_q[flip] = np.where(np.isfinite(gap_f[flip]), np.inf, 7.0)
    cand = rng.random(n) < 0.8
    err = rng.random(n) < 0.03
    out = pq.strict_pair(gap_f, gap_q, cand, err)
    for tag, g in (("float", gap_f), ("fixed", gap_q)):
        acc = [i for i in range(n) if cand[i] and not np.isfinite(g[i])]
        assert out[f"{tag}_accepted"] == len(acc)
        assert out[f"{tag}_errors"] == sum(err[i] for i in acc)
        assert out[f"{tag}_reject_pct"] == pytest.approx(100 * (1 - len(acc) / cand.sum()))
    diff = [i for i in range(n) if cand[i] and np.isfinite(gap_f[i]) != np.isfinite(gap_q[i])]
    assert out["verdict_disagree"] == len(diff)
    assert out["rejected_float_only"] + out["rejected_fixed_only"] == len(diff)
    assert out["reject_diff_pp"] == pytest.approx(out["fixed_reject_pct"] - out["float_reject_pct"])


class _Run:
    def __init__(self, quant, **over):
        self.dir = pathlib.Path(f"run_{quant}")
        pge = dict(backend="python_sync_hardware", gap_type="prior_weight", over_grow_step=5,
                   bits_per_step=4, quant=quant)
        self.config = dict(pge=pge, instance="x", dem="raw", seed=1, chunk_shots=100,
                           sample_meta=dict(circuit_sha256="abc"))
        for k, v in over.items():
            (pge if k in pge else self.config)[k] = v


def test_check_pair_refuses_anything_but_the_number_format():
    pq.check_pair(_Run(None), _Run(list(pq.QUANT)))
    with pytest.raises(ValueError, match="expected float"):
        pq.check_pair(_Run(None), _Run([4, 16, 16]))
    with pytest.raises(ValueError, match="PGE configs differ"):
        pq.check_pair(_Run(None), _Run(list(pq.QUANT), bits_per_step=1))
    with pytest.raises(ValueError, match="chunk_shots differs"):
        pq.check_pair(_Run(None), _Run(list(pq.QUANT), chunk_shots=50))


def test_cutoff_applies_to_pairs(tmp_path, monkeypatch):
    """A pair with < MIN_ERRORS in either precision is omitted as a whole."""
    errors = {1: (40, 30), 2: (9, 4), 3: (3, 12)}          # eta -> (float, fixed) errors
    monkeypatch.setattr(pq, "CIRCUITS", [("fam", "cell", "dec", "Cell")])
    monkeypatch.setattr(pq, "ETAS", tuple(errors))

    def fake_pair(gap_f, gap_q, cand, err):
        e = errors[int(gap_f[0])]
        return dict(float_errors=e[0], fixed_errors=e[1])

    class FakeRun:
        def __init__(self, path, n=None):
            self.dir = pathlib.Path(path)
            self.shots = 10
            self.seed = 1
            self.config = dict(chunk_shots=10)
            eta = int(self.dir.name.split("ogs")[1].split("_")[0]) if "ogs" in self.dir.name else 0
            self.final_gap = np.full(10, eta, np.float32)
            self.arrays = dict(error=np.zeros((10, 1), bool), reject=np.zeros(10, bool))

    monkeypatch.setattr(pq, "PGERun", FakeRun)
    monkeypatch.setattr(pq, "DecodeRun", FakeRun)
    monkeypatch.setattr(pq, "check_pair", lambda f, q: None)
    monkeypatch.setattr(pq, "strict_pair", fake_pair)
    pairs, omitted = pq.load(tmp_path)
    assert pairs.eta.tolist() == [1]
    assert omitted.eta.tolist() == [2, 3]


def test_figure_and_tables(tmp_path):
    rows = []
    for family, cell, dec, label in pq.CIRCUITS:
        for k, eta in enumerate((1, 5, 20)):
            rows.append(dict(cell=cell, eta=eta, float_reject_pct=10 + 10 * k,
                             float_ler=1e-3 / 3 ** k, fixed_reject_pct=10.2 + 10 * k,
                             fixed_ler=1.1e-3 / 3 ** k))
    import pandas as pd
    pdf = pq.figure(pd.DataFrame(rows), tmp_path)
    assert pdf.exists() and pdf.with_suffix(".png").exists()


def test_from_csv_redraws_the_tracked_figure(tmp_path):
    src = pathlib.Path(__file__).resolve().parents[1] / "result" / "figures" / "quant" / "pairs.csv"
    if not src.exists():
        pytest.skip("tracked pairs.csv missing")
    shutil.copy(src, tmp_path)
    pq.main(["--from-csv", "--out", str(tmp_path)])
    assert (tmp_path / "quant_ler.png").exists() and (tmp_path / "quant_ler.pdf").exists()
    assert not (tmp_path / "omitted.csv").exists()
