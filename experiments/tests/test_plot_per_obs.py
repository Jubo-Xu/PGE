"""plot_per_obs counting: distinct flagged observables per shot, checks, common view."""
import json
import pathlib
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "analyze"))
import plot_per_obs as po  # noqa: E402

INF = np.inf


def trajectories(n=300, rounds=5, k=6, seed=1):
    """random per-obs trajectories that only ever decrease (running minimum), block = min"""
    rng = np.random.default_rng(seed)
    first = np.where(rng.random((n, k)) < 0.3, rng.integers(0, rounds, (n, k)), rounds)
    val = rng.random((n, k)).astype(np.float32) * 10
    r = np.arange(rounds)[None, :, None]
    per_obs = np.where(r >= first[:, None, :], val[:, None, :], INF).astype(np.float32)
    return per_obs, per_obs.min(axis=2)


def test_count_is_distinct_observables_flagged_in_any_round():
    per_obs, block = trajectories()
    n, bad_block, bad_last = po.count_flags(per_obs, block)
    assert bad_block == 0 and bad_last == 0
    brute = [sum(any(np.isfinite(per_obs[s, t, l]) for t in range(per_obs.shape[1]))
                 for l in range(per_obs.shape[2])) for s in range(len(per_obs))]
    assert n.tolist() == brute


def test_checks_catch_inconsistent_shots():
    per_obs, block = trajectories()
    s = int(np.flatnonzero(np.isfinite(per_obs[:, -1, 0]))[0])
    per_obs[s, -1, 0] = INF                      # flagged earlier, not at the last round
    t = int(np.flatnonzero(~np.isfinite(block).any(axis=1))[0])
    block[t, 2] = 1.0                            # block flagged, no observable flagged
    _, bad_block, bad_last = po.count_flags(per_obs, block)
    assert (bad_block, bad_last) == (1, 1)


def test_summary():
    hist = np.array([90, 2, 0, 3, 5])            # 4 observables; 10 flagged shots
    s = po.summary(hist)
    assert s["shots"] == 100 and s["flagged_shots"] == 10
    assert s["flagged_fraction"] == pytest.approx(0.1)
    assert s["mean_flagged"] == pytest.approx((2 * 1 + 3 * 3 + 5 * 4) / 10)
    assert s["median_flagged"] == 3.5
    assert s["fewer_than_all_fraction"] == pytest.approx(0.5)
    assert s["exactly_one_fraction"] == pytest.approx(0.2)
    assert s["all_flagged_fraction"] == pytest.approx(0.5)


def fake_run(root, cell, eta, chunks, chunk_shots, k, seed):
    d = root / po.FAMILY / cell / "pge" / po.run_name(eta)
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps(dict(chunk_shots=chunk_shots, seed=1,
                                                   n_observables=k, per_obs=True)))
    parts = []
    for c in range(chunks):
        per_obs, block = trajectories(chunk_shots, 4, k, seed=seed + c)
        np.savez(d / f"chunk{c}.npz", gap_per_obs_trajectory=per_obs, gap_trajectory=block,
                 meta=json.dumps({}))
        parts.append(per_obs)
    return np.concatenate(parts)


def test_common_view_and_chunked_histogram(tmp_path):
    cell = "bb_test"
    full = {e: fake_run(tmp_path, cell, e, ch, 50, 5, 10 * e)
            for e, ch in ((1, 3), (5, 2), (20, 3))}
    runs = po.common_view(tmp_path, cell)
    assert {r.shots for r in runs.values()} == {100}          # eta 5 holds 2 chunks only
    for e, run in runs.items():
        hist, bad_block, bad_last = po.histogram(run)
        direct = np.isfinite(full[e][:100]).any(axis=1).sum(axis=1)
        assert hist.tolist() == np.bincount(direct, minlength=6).tolist()
        assert bad_block == bad_last == 0


def test_run_name_backend():
    assert po.run_name(5) == "python_sync_hardware__prior_weight_min__ogs5_bps4__float__s1"
    assert po.run_name(5, "cpp") == "cpp__prior_weight_min__ogs5_bps4__float__s1"


def test_from_csv_redraws_the_tracked_figure(tmp_path):
    src = pathlib.Path(__file__).resolve().parents[1] / "result" / "figures" / "per_obs" / "distribution.csv"
    if not src.exists():
        pytest.skip("tracked distribution.csv missing")
    shutil.copy(src, tmp_path)
    po.main(["--from-csv", "--out", str(tmp_path)])
    assert (tmp_path / "per_obs_flags.png").exists() and (tmp_path / "per_obs_flags.pdf").exists()
    assert not (tmp_path / "table.csv").exists()
