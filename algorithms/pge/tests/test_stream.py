"""pge.Stream (one shot at a time, caller-owned clock) against decode_batch."""

from __future__ import annotations

import numpy as np
import pytest

import pge
from pge import StreamStatus

from conftest import small_dems

SHOTS = {"surface_d3r3p0.001": 300, "surface_d5r5p0.001": 100, "color_d3r3p0.001": 200,
         "bb_n72d6r6p0.001": 80, "cultivation_d3d9p0.001": 60, "fold_f3p0.001": 40}


def _dem_and_dets(stim, path, n=None, seed=5):
    dem = stim.DetectorErrorModel.from_file(str(path))
    dets = dem.compile_sampler(seed=seed).sample(n or SHOTS.get(path.stem, 40))[0]
    return dem, dets


def _batch_paced(s, words_of_shot, stop_on_decision=True):
    """Feed, grow to idle, next round: the pge_jit pacing."""
    s.begin()
    statuses = []
    for word in words_of_shot:
        s.feed_round(word)
        statuses.append(s.run_to_idle())
        if stop_on_decision and s.decided:
            break
    return statuses


@pytest.mark.parametrize("path", small_dems(), ids=lambda p: p.stem)
@pytest.mark.parametrize("spec", [None, (4, 8, 16, 16)], ids=["float", "q4.8.16.16"])
def test_batch_pacing_equals_decode_batch(path, spec, stim):
    dem, dets = _dem_and_dets(stim, path)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, quant=spec)
    ref = est.decode_batch(dets, stats=True)
    words = est.split_rounds(dets)
    s = est.stream()                      # prior_weight, no threshold: runs to the end
    for i in range(len(dets)):
        _batch_paced(s, [w[i] for w in words])
        r = s.result()
        assert s.round == est.total_rounds - 1 and not s.decided
        assert r["gap"] == ref.gap[i]
        np.testing.assert_array_equal(r["gap_per_obs"], ref.gap_per_obs[i])
        assert r["n_null_logical"] == ref.n_null_logical[i]
        assert r["n_null_stab"] == ref.n_null_stab[i]
        np.testing.assert_array_equal(r["n_null_logical_obs"], ref.n_null_logical_obs[i])
        assert r["rejected"] == bool(ref.logical_error[i])
        assert r["stuck"] == bool(ref.stuck[i])
        for k in ("n_steps", "n_clusters", "n_valid_clusters", "max_cluster_dets",
                  "max_cluster_faults", "max_total_rows", "first_round_le", "max_growing"):
            assert r["stats"][k] == ref.stats[k][i], k
        assert r["n_steps"] == ref.stats["n_steps"][i]


def test_binary_stream_decides_at_first_flip(stim):
    path = [p for p in small_dems() if p.stem == "cultivation_d3d9p0.001"][0]
    dem, dets = _dem_and_dets(stim, path, n=150)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4, gap_type="binary")
    ref = est.decode_batch(dets, stats=True, threshold=0.0, early_stop=True)
    full = est.decode_batch(dets, stats=True)
    words = est.split_rounds(dets)
    s = est.stream()                      # binary: threshold 0 by default
    n_decided = 0
    for i in range(len(dets)):
        statuses = _batch_paced(s, [w[i] for w in words])
        if ref.gap[i] == -np.inf:
            n_decided += 1
            assert s.decided and statuses[-1] == StreamStatus.Decided
            assert s.decision_round == full.stats["first_round_le"][i] == ref.termination_round[i]
            assert s.round == s.decision_round
            # the stream stops inside the round: no more steps than the batch's early stop
            assert s.n_steps <= ref.stats["n_steps"][i]
            # a decided stream does nothing more
            assert s.step(10) == StreamStatus.Decided
        else:
            assert not s.decided and s.gap == np.inf
            assert s.n_steps == full.stats["n_steps"][i]
    assert n_decided > 0


def test_step_budget_and_statuses(stim):
    path = [p for p in small_dems() if p.stem == "surface_d5r5p0.001"][0]
    dem, dets = _dem_and_dets(stim, path, n=60)
    est = pge.PGE(dem, over_grow_step=5, bits_per_step=2)
    ref = est.decode_batch(dets, stats=True)
    words = est.split_rounds(dets)
    s = est.stream()
    for i in range(len(dets)):
        s.begin()
        assert s.round == -1 and s.step(5) == StreamStatus.Idle     # nothing seeded yet
        steps = 0
        for word in [w[i] for w in words]:
            s.feed_round(word)
            while True:
                before = s.n_steps
                st = s.step(3)
                assert s.n_steps - before <= 3
                if st == StreamStatus.BudgetUsed:
                    assert s.n_steps - before == 3
                    continue
                assert st == StreamStatus.Idle
                break
        assert s.n_steps == ref.stats["n_steps"][i]
        assert s.gap == ref.gap[i]


def test_feed_round_formats_and_errors(stim):
    path = [p for p in small_dems() if p.stem == "surface_d3r3p0.001"][0]
    dem, dets = _dem_and_dets(stim, path, n=20)
    est = pge.PGE(dem, over_grow_step=3, bits_per_step=1)
    ref = est.decode_batch(dets)
    words = est.split_rounds(dets)
    s = est.stream()
    for i in range(len(dets)):
        s.begin()
        for r, w in enumerate(words):
            idx = est.model.round_dets(r)
            bits = dets[i, idx]
            if r % 2 == 0:
                s.feed_round(bits)                 # bool over the round's detectors
            else:
                s.feed_round(w[i])                 # packed word
            s.run_to_idle()
        assert s.gap == ref.gap[i]
        with pytest.raises(ValueError):
            s.feed_round(words[0][i])              # every round has arrived
    s.begin()
    with pytest.raises(ValueError):
        s.feed_round(np.zeros(est.model.round_dets(0).size + 1, dtype=bool))


def test_state_snapshot_is_consistent(stim):
    path = [p for p in small_dems() if p.stem == "cultivation_d3d9p0.001"][0]
    dem, dets = _dem_and_dets(stim, path, n=25)
    est = pge.PGE(dem, over_grow_step=15, bits_per_step=4)
    words = est.split_rounds(dets)
    fault_det_ptr, fault_det = est.model.fault_det_ptr, est.model.fault_det
    s = est.stream(record_faults=True)
    seen_merge = False
    for i in range(len(dets)):
        s.begin()
        for word in [w[i] for w in words]:
            s.feed_round(word)
            while s.step(1) == StreamStatus.BudgetUsed:
                st = s.state()
                owner = st["owner"]
                for c in st["clusters"]:
                    if not c["active"]:
                        seen_merge = True
                        continue
                    assert (owner[c["dets"]] == c["id"]).all()
                    assert set(c["boundary"]) <= set(c["dets"])
                    assert len(c["faults"]) == c["n_faults"]
                    # every detector of an absorbed fault belongs to the cluster
                    for j in c["faults"]:
                        assert (owner[fault_det[fault_det_ptr[j]:fault_det_ptr[j + 1]]] == c["id"]).all()
                    if c["paused"]:
                        assert c["unblock_round"] > st["round"]
                live = [c for c in st["clusters"] if c["active"]]
                assert sum(len(c["dets"]) for c in live) == (owner >= 0).sum()
        final = s.state()
        live = [c for c in final["clusters"] if c["active"]]
        assert sum(c["n_faults"] for c in live) == sum(len(c["faults"]) for c in live)
        assert all(c["valid"] and not c["paused"] for c in live)
    assert seen_merge


def test_split_rounds_round_trip(stim):
    path = [p for p in small_dems() if p.stem == "cultivation_d3d9p0.001"][0]
    dem, dets = _dem_and_dets(stim, path, n=30)
    est = pge.PGE(dem)
    words = est.split_rounds(dets)
    assert len(words) == est.total_rounds
    back = np.zeros_like(dets, dtype=bool)
    for r, w in enumerate(words):
        idx = est.model.round_dets(r)
        assert w.shape == (len(dets), est.model.round_word_bytes(r))
        back[:, idx] = np.unpackbits(w, axis=1, bitorder="little")[:, :idx.size].astype(bool)
    assert np.array_equal(back, dets.astype(bool))
    assert np.array_equal(np.concatenate([est.model.round_dets(r) for r in range(est.total_rounds)]),
                          np.sort(np.concatenate([est.model.round_dets(r) for r in range(est.total_rounds)])))
