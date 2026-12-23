"""plot_case_c matching: exact matched acceptance, shared ranking, tie ranges."""
import pathlib
import shutil
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analyze"))
import plot_case_c as pc  # noqa: E402


def data(n=400, seed=1):
    rng = np.random.default_rng(seed)
    score = rng.integers(0, 12, n).astype(float)          # heavy ties
    err = rng.random(n) < 0.15 + 0.3 * (score < 4)        # less confident -> more errors
    passed = rng.random(n) < 0.8
    return err, score, passed


def brute_top_k(err, score, key, k, allowed):
    """top k of the allowed shots by (score desc, key asc), as an index set"""
    idx = [i for i in range(len(err)) if allowed[i]]
    idx.sort(key=lambda i: (-score[i], key[i]))
    return set(idx[:k])


def test_both_workflows_accept_exactly_k_with_the_shared_ranking():
    err, score, passed = data()
    m = pc.Matcher(err, score)
    key = np.random.default_rng(pc.TIE_SEED).random(len(err))
    pge = m.workflow(passed)
    for k in (1, 7, 50, 199, int(passed.sum())):
        row = m.point(k, pge)
        assert row["accepted"] == k and row["feasible"]
        g = brute_top_k(err, score, key, k, np.ones(len(err), bool))
        c = brute_top_k(err, score, key, k, passed)
        assert row["gap_errors"] == sum(err[i] for i in g)
        assert row["pge_gap_errors"] == sum(err[i] for i in c)
        assert all(passed[i] for i in c)


def test_tie_range_brackets_every_tie_break():
    err, score, passed = data(seed=2)
    m = pc.Matcher(err, score)
    for k in (10, 60, 150, 300):
        row = m.point(k)
        t = row["gap_threshold_score"]
        above = score > t
        tied = np.flatnonzero(score == t)
        pick = k - int(above.sum())
        e_t = int(err[tied].sum())
        # errors-first and errors-last orders inside the tie group
        assert row["gap_errors_max"] == int(err[above].sum()) + min(pick, e_t)
        assert row["gap_errors_min"] == int(err[above].sum()) + max(0, pick - (len(tied) - e_t))
        for seed in range(20):                            # any other random tie-break
            e = pc.Matcher(err, score, seed=seed).point(k)["gap_errors"]
            assert row["gap_errors_min"] <= e <= row["gap_errors_max"]


def test_pge_passing_everything_equals_gap_alone():
    err, score, _ = data(seed=3)
    m = pc.Matcher(err, score)
    pge = m.workflow(np.ones(len(err), bool))
    df = pc.finish(pd.DataFrame([m.point(k, pge) for k in (20, 100, 250)]))
    assert (df.pge_gap_errors == df.gap_errors).all()
    assert np.allclose(df.ler_ratio.dropna(), 1.0)


def test_curve_ends_at_one_minus_r():
    err, score, passed = data(seed=4)
    m = pc.Matcher(err, score)
    pge = m.workflow(passed)
    npass = int(passed.sum())
    assert m.point(npass, pge)["feasible"]
    assert not m.point(npass + 1, pge)["feasible"]
    assert m.point(npass, pge)["pge_gap_errors"] == int(err[passed].sum())


def test_panel_a_targets():
    t = pc.panel_a_targets()
    assert t[0] == pytest.approx(0.5) and t[-1] == pytest.approx(1.0)
    assert np.allclose(np.diff([x for x in t if x <= 0.88]), 0.01)
    assert np.allclose(np.diff([x for x in t if x >= 0.88]), 0.005)


def test_from_csv_redraws_the_tracked_figure(tmp_path):
    src = pathlib.Path(__file__).resolve().parents[1] / "result" / "figures" / "case_c"
    if not (src / "panel_a.csv").exists():
        pytest.skip("tracked panel CSVs missing")
    for f in ("panel_a.csv", "panel_b.csv"):
        shutil.copy(src / f, tmp_path)
    gap_a, curves_a, traj = pc.read_tables(tmp_path)
    assert list(curves_a) == pc.ETAS_A and set(traj) == {(c, e) for c, _ in pc.TRAJECTORIES for e in pc.ETAS_B}
    assert curves_a[1].curve_end.dtype == bool and curves_a[1].curve_end.sum() == 1
    pc.main(["--from-csv", "--out", str(tmp_path)])
    assert (tmp_path / "case_c_combined.png").exists() and (tmp_path / "case_c_combined.pdf").exists()
