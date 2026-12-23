"""pge.ThreadedStream: the engine on its own thread, rounds pushed from here."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

import pge

from conftest import small_dems


def _case(stim, stem, n, seed=21, **kw):
    path = [p for p in small_dems() if p.stem == stem][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = dem.compile_sampler(seed=seed).sample(n)[0]
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, **kw)
    return est, dets, est.split_rounds(dets)


def _check_against_batch(res, ref, full, i):
    assert res["shot"] == i
    assert res["gap"] == ref.gap[i]
    assert res["rejected"] == bool(full.logical_error[i])
    assert res["first_round_le"] == full.stats["first_round_le"][i]
    if res["decided"]:
        assert res["decision_round"] == ref.termination_round[i]
        assert res["rounds_fed"] == res["decision_round"] + 1
    else:
        assert res["rounds_fed"] == full.trajectory.shape[1] if full.trajectory is not None else True


@pytest.mark.parametrize("spec", [None, (4, 8, 16, 16)], ids=["float", "q4.8.16.16"])
def test_slow_producer_equals_decode_batch(spec, stim):
    """Rounds pushed only once the engine is idle: deterministic, == decode_batch."""
    est, dets, words = _case(stim, "cultivation_d3d9p0.001", 60, gap_type="binary", quant=spec)
    ref = est.decode_batch(dets, stats=True, threshold=0.0, early_stop=True)
    full = est.decode_batch(dets, stats=True)
    with est.stream(threaded=True) as ts:
        for i in range(len(dets)):
            ts.begin()
            for w in words:
                if not ts.feed_round(w[i]):
                    break
                assert ts.wait_idle(timeout=5.0)   # explicit: the engine grew this round to quiescence
            r = ts.next_result(timeout=5.0)
            assert r is not None
            _check_against_batch(r, ref, full, i)
            if r["decided"]:
                assert r["n_steps"] <= ref.stats["n_steps"][i]
            else:
                assert r["n_steps"] == full.stats["n_steps"][i]
                assert r["rounds_fed"] == est.total_rounds
            assert r["t_begin"] <= r["t_result"]
            assert r["t_last_round"] >= 0 or r["decided"]
        assert ts.pending == 0
        assert ts.results() == []
    assert ts.closed


def test_fast_producer_all_reported_in_order(stim):
    """Fast producer: every shot reported once, in order; decisions never earlier than the batch."""
    est, dets, words = _case(stim, "cultivation_d3d9p0.001", 1500, gap_type="binary")
    ref = est.decode_batch(dets, threshold=0.0, early_stop=True)
    got = []
    with est.stream(threaded=True, queue_rounds=256) as ts:
        for i in range(len(dets)):
            ts.feed_shot([w[i] for w in words])
            got.extend(ts.results())
        while len(got) < len(dets):
            r = ts.next_result(timeout=10.0)
            assert r is not None
            got.append(r)
        assert ts.pending == 0
    assert [r["shot"] for r in got] == list(range(len(dets)))
    rej = np.array([r["rejected"] for r in got])
    agree = (rej == (ref.gap == -np.inf)).mean()
    assert agree > 0.95
    both = [r for r in got if r["decided"] and ref.gap[r["shot"]] == -np.inf]
    assert all(r["decision_round"] >= ref.termination_round[r["shot"]] for r in both)
    # a shot whose last round was pushed knows its time; the others were decided
    # before the producer got there (feed_shot stops on the decision)
    assert all(r["t_last_round"] >= 0 or r["decided"] for r in got)
    assert sum(r["t_last_round"] >= 0 for r in got) > 0.5 * len(got)


def test_callback_and_feed_round_return(stim):
    est, dets, words = _case(stim, "surface_d5r5p0.001", 200, gap_type="binary")
    ref = est.decode_batch(dets, threshold=0.0, early_stop=True)
    seen = []
    lock = threading.Lock()

    def on_result(r):
        with lock:
            seen.append(r)

    stopped_early = 0
    with est.stream(threaded=True, on_result=on_result) as ts:
        for i in range(len(dets)):
            sid = ts.begin()
            assert ts.is_open(sid)
            for w in words:
                if not ts.feed_round(w[i]):
                    stopped_early += 1
                    assert not ts.is_open(sid)
                    break
                time.sleep(0.0005)
            r = ts.next_result(timeout=5.0)
            assert r["shot"] == sid and r["rejected"] == (ref.gap[i] == -np.inf)
        assert ts.pending == 0
    with lock:
        assert [r["shot"] for r in seen] == list(range(len(dets)))
        assert all(r["rejected"] == (ref.gap[r["shot"]] == -np.inf) for r in seen)
    # the engine decides before the shot's tail; feed_round's return value tells the producer
    assert stopped_early > 0
    assert stopped_early <= int((ref.gap == -np.inf).sum())


def test_small_queue_back_pressure(stim):
    est, dets, words = _case(stim, "bb_n72d6r6p0.001", 300)      # prior weight, no threshold
    ref = est.decode_batch(dets)
    with est.stream(threaded=True, queue_rounds=4) as ts:
        for i in range(len(dets)):
            ts.feed_shot([w[i] for w in words])
        got = [ts.next_result(timeout=10.0) for _ in range(len(dets))]
    assert all(r is not None for r in got)
    assert [r["shot"] for r in got] == list(range(len(dets)))
    assert not any(r["decided"] for r in got)
    assert all(r["rounds_fed"] == est.total_rounds for r in got)
    # schedule effect: gaps may differ from the batch; the flagged set agrees in
    # most shots (88-92 % observed here, load dependent)
    gaps = np.array([r["gap"] for r in got])
    assert (np.isfinite(gaps) == np.isfinite(ref.gap)).mean() > 0.8
    for r in got:
        assert r["gap"] == min(r["gap_per_obs"])


def test_protocol_errors(stim):
    est, dets, words = _case(stim, "surface_d3r3p0.001", 5, gap_type="binary")
    ts = est.stream(threaded=True)
    ts.begin()
    ts.feed_round(words[0][0])
    with pytest.raises(ValueError):
        ts.begin()                                   # previous shot incomplete
    with pytest.raises(ValueError):
        ts.feed_round(np.zeros(est.model.round_dets(1).size + 3, dtype=bool))
    for w in words[1:]:
        ts.feed_round(w[0])
    with pytest.raises(ValueError):
        ts.feed_round(words[0][0])                   # all rounds fed
    assert ts.next_result(timeout=5.0)["shot"] == 0
    ts.close()
    with pytest.raises(RuntimeError):
        ts.begin()
    ts.close()                                       # idempotent
