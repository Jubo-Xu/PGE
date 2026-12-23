"""pge.PGE.simulate_schedule: the arrival-schedule simulation."""

from __future__ import annotations

import numpy as np
import pytest

import pge

from conftest import small_dems


def _dem_and_dets(stim, stem, n, seed=13):
    path = [p for p in small_dems() if p.stem == stem][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    return dem, dem.compile_sampler(seed=seed).sample(n)[0]


@pytest.mark.parametrize("stem", ["surface_d5r5p0.001", "cultivation_d3d9p0.001", "bb_n72d6r6p0.001"])
@pytest.mark.parametrize("gap_type", ["binary", "prior_weight"])
def test_slow_arrival_equals_decode_batch(stem, gap_type, stim):
    dem, dets = _dem_and_dets(stim, stem, 120)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, gap_type=gap_type)
    ref = est.decode_batch(dets, stats=True, threshold=0.0 if gap_type == "binary" else None,
                           early_stop=gap_type == "binary")
    full = est.decode_batch(dets, stats=True)
    period = int(full.stats["n_steps"].max()) + 1       # every shot finishes a round before the next arrives
    res = est.simulate_schedule(dets, period)
    np.testing.assert_array_equal(res.gap, ref.gap)
    if gap_type == "binary":
        # the stream stops at the first flip; decode_batch finishes the round,
        # by which time further observables may have flipped
        und = ~res.decided.astype(bool)
        np.testing.assert_array_equal(res.gap_per_obs[und], ref.gap_per_obs[und])
        flagged_sw = (res.gap_per_obs == -np.inf)
        flagged_ref = (ref.gap_per_obs == -np.inf)
        assert (flagged_sw <= flagged_ref).all() and (flagged_sw.any(axis=1) == flagged_ref.any(axis=1)).all()
    else:
        np.testing.assert_array_equal(res.gap_per_obs, ref.gap_per_obs)
    np.testing.assert_array_equal(res.rejected.astype(bool), full.logical_error)
    np.testing.assert_array_equal(res.first_round_le, full.stats["first_round_le"])
    assert not res.stuck.any()
    if gap_type == "binary":
        # a decided shot stops inside the round, before the flagged cluster is
        # valid, so its null counts over valid clusters are not comparable
        und = ~res.decided.astype(bool)
        np.testing.assert_array_equal(res.n_null_logical[und], ref.n_null_logical[und])
        np.testing.assert_array_equal(res.decided.astype(bool), ref.gap == -np.inf)
        np.testing.assert_array_equal(res.decision_round, ref.termination_round)
        np.testing.assert_array_equal(res.rounds_fed, np.where(res.decided, res.decision_round + 1, est.total_rounds))
        assert (res.n_steps <= ref.stats["n_steps"]).all()
        # an early decision ends before the last arrival; everything else ends after it
        assert (res.after_last[res.early] < 0).all()
        assert (res.after_last[~res.early] >= 0).all()
        assert res.early.any()
    else:
        assert not res.decided.any()
        np.testing.assert_array_equal(res.n_null_logical, ref.n_null_logical)
        np.testing.assert_array_equal(res.n_steps, full.stats["n_steps"])
        np.testing.assert_array_equal(res.rounds_fed, est.total_rounds)
    # time accounting: the end is the last arrival plus the work after it, or earlier
    last = (est.total_rounds - 1) * period
    assert (res.end_step[~res.early] >= last).all()
    assert (res.end_step <= last + res.n_steps).all()


def test_fast_arrival_schedule_effect(stim):
    dem, dets = _dem_and_dets(stim, "cultivation_d3d9p0.001", 400)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, gap_type="binary")
    ref = est.decode_batch(dets, stats=True, threshold=0.0, early_stop=True)
    slow = est.simulate_schedule(dets, 10 ** 6)
    fast = est.simulate_schedule(dets, 1)                 # a round per step: everything queues up
    np.testing.assert_array_equal(slow.gap, ref.gap)
    # same shots are flagged in the vast majority of cases; the decision never comes earlier
    agree = (fast.rejected == slow.rejected).mean()
    assert agree > 0.9
    both = (fast.decided & slow.decided).astype(bool)
    assert (fast.decision_round[both] >= slow.decision_round[both]).all()
    assert (fast.decision_round[both] > slow.decision_round[both]).any()
    # the work queues behind the arrivals: fewer early decisions, and a decision
    # never comes before the arrival of the round it is taken in
    assert fast.early.sum() < slow.early.sum()
    dec = fast.decided.astype(bool)
    assert (fast.end_step[dec] >= fast.decision_round[dec]).all()
    assert (fast.end_step[~dec] >= est.total_rounds - 1).all()


def test_arrival_forms_and_errors(stim):
    dem, dets = _dem_and_dets(stim, "surface_d5r5p0.001", 30)
    est = pge.PGE(dem, over_grow_step=3, bits_per_step=2, gap_type="binary")
    a = est.simulate_schedule(dets, 7)
    b = est.simulate_schedule(dets, np.arange(est.total_rounds) * 7)
    for k in ("gap", "rejected", "decision_round", "end_step", "n_steps"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    np.testing.assert_array_equal(a.arrival, np.arange(est.total_rounds) * 7)
    c = est.simulate_schedule(dets, 7, threads=2)
    np.testing.assert_array_equal(c.end_step, a.end_step)
    with pytest.raises(ValueError):
        est.simulate_schedule(dets, np.zeros(est.total_rounds + 1))
    with pytest.raises(ValueError):
        est.simulate_schedule(dets, np.arange(est.total_rounds)[::-1])


def test_prior_weight_threshold_decides_inside_a_round(stim):
    dem, dets = _dem_and_dets(stim, "cultivation_d3d9p0.001", 200)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4)       # prior weight
    full = est.decode_batch(dets, stats=True, trajectory=True)
    res = est.simulate_schedule(dets, 10 ** 6, threshold=30.0)
    # a decided shot has some round whose batch gap is below the threshold, and
    # the decision falls no later than the first such round
    for i in range(len(dets)):
        below = np.where(full.trajectory[i] < 30.0)[0]
        if res.decided[i]:
            assert below.size and res.decision_round[i] <= below[0]
            assert res.n_steps[i] <= full.stats["n_steps"][i]
        else:
            assert res.gap[i] == full.gap[i]
    assert res.decided.any()
