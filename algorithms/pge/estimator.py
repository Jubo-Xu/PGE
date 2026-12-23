"""The user-facing estimator: a Model plus the growth / gap configuration."""

from __future__ import annotations

import dataclasses
import time
from typing import Any

import numpy as np

from . import _core
from ._core import BatchOptions, GapRule, GapType, Model, Quant, StreamStatus
from . import load_model

_AGGREGATES = {"min": 0, "max": 1, "sum": 2}
_NULL_VECTORS = {None: 0, False: 0, "none": 0, "logical": 1, "all": 2, True: 2}


@dataclasses.dataclass
class NullVectors:
    """Null-space basis vectors of a batch (the basis fixed by the processing order), CSR over shots.

    Record k (``shot_ptr[s] <= k < shot_ptr[s+1]``): ``fault[fault_ptr[k]:fault_ptr[k+1]]`` fault ids,
    ``weight[k]`` prior weight in nats, ``flip[k]`` observable bits, ``cluster[k]`` / ``round[k]`` origin.
    """
    shot_ptr: np.ndarray
    cluster: np.ndarray
    round: np.ndarray
    flip: np.ndarray
    weight: np.ndarray
    fault_ptr: np.ndarray
    fault: np.ndarray

    def of_shot(self, s: int) -> list[tuple[np.ndarray, float, int]]:
        """[(fault ids, weight, flip mask)] of shot s."""
        out = []
        for k in range(self.shot_ptr[s], self.shot_ptr[s + 1]):
            out.append((self.fault[self.fault_ptr[k]:self.fault_ptr[k + 1]], float(self.weight[k]), int(self.flip[k])))
        return out


@dataclasses.dataclass
class BatchResult:
    """Outputs of :meth:`PGE.decode_batch`; arrays are indexed by shot.

    gap                 final block gap in nats (+inf = no logical error; binary: -inf / +inf
                        by the hardware rule, sticky from the first flip, stuck included)
    gap_per_obs         (shots, n_obs) per-observable gaps (binary / prior_weight only, else None)
    n_null_logical      logical-flipping null-basis vectors over the final valid clusters
    n_null_stab         stabiliser null-basis vectors
    n_null_logical_obs  (shots, n_obs) per-observable counts
    logical_error       n_null_logical > 0 (the strict reject flag)
    termination_round   first round with gap < ``threshold`` (-1 = none); None without threshold
    stuck               shot whose syndrome is inconsistent with the model
    trajectory          (shots, rounds) gap after each round, or None
    trajectory_per_obs  (shots, rounds, n_obs) or None
    stats               dict of per-shot statistics, or None
    null_vectors        :class:`NullVectors`, or None
    """
    gap: np.ndarray
    gap_per_obs: np.ndarray | None
    n_null_logical: np.ndarray
    n_null_stab: np.ndarray
    n_null_logical_obs: np.ndarray
    termination_round: np.ndarray | None
    stuck: np.ndarray
    trajectory: np.ndarray | None
    trajectory_per_obs: np.ndarray | None
    stats: dict[str, np.ndarray] | None
    null_vectors: NullVectors | None

    @property
    def logical_error(self) -> np.ndarray:
        return self.n_null_logical > 0

    @property
    def shots(self) -> int:
        return int(self.gap.shape[0])


@dataclasses.dataclass
class ScheduleResult:
    """Outputs of :meth:`PGE.simulate_schedule`; arrays indexed by shot, time in growth steps.

    gap, gap_per_obs    values at the end of the shot
    rejected            hardware N_L > 0 flag (or stuck) at the end
    stuck               syndrome inconsistent with the model
    decided             ended by the threshold (before or after the last round)
    decision_round      rounds fed when decided (-1 = not decided)
    rounds_fed          rounds fed at the end
    end_step            time of the end: the decision, or idle after the last round
    after_last          end_step - arrival of the last round (negative = early decision)
    n_steps             growth steps done
    first_round_le      round of the first logical-flipping null vector (-1 = none)
    n_null_logical      logical-flipping null-basis vectors over the final valid clusters
    arrival             the schedule used, (rounds,)
    """
    gap: np.ndarray
    gap_per_obs: np.ndarray | None
    rejected: np.ndarray
    stuck: np.ndarray
    decided: np.ndarray
    decision_round: np.ndarray
    rounds_fed: np.ndarray
    end_step: np.ndarray
    after_last: np.ndarray
    n_steps: np.ndarray
    first_round_le: np.ndarray
    n_null_logical: np.ndarray
    arrival: np.ndarray

    @property
    def early(self) -> np.ndarray:
        """Decided before the last round arrived."""
        return self.decided.astype(bool) & (self.after_last < 0)

    @property
    def shots(self) -> int:
        return int(self.gap.shape[0])


def pack_detectors(dets: np.ndarray, n_det: int) -> np.ndarray:
    """(shots, n_det) bool/0-1 array or (shots, ceil(n_det/8)) packed uint8 -> packed uint8."""
    dets = np.asarray(dets)
    if dets.ndim != 2:
        raise ValueError(f"detectors must be 2-D (shots, n_det) or (shots, bytes), got shape {dets.shape}")
    nbytes = (n_det + 7) // 8
    if dets.dtype == np.uint8 and dets.shape[1] == nbytes and n_det != nbytes:
        return np.ascontiguousarray(dets)
    if dets.shape[1] == n_det:
        return np.packbits(dets.astype(bool), axis=1, bitorder="little")
    if dets.dtype == np.uint8 and dets.shape[1] == nbytes:
        return np.ascontiguousarray(dets)
    raise ValueError(f"detectors have {dets.shape[1]} columns; expected {n_det} bits or {nbytes} packed bytes")


class Stream:
    """One shot at a time; the caller owns the clock (see :meth:`PGE.stream`).

    ``feed_round(word)`` takes the next round's detectors (bool over
    ``model.round_dets(round + 1)`` or packed little-endian); ``step(budget)``
    spends at most ``budget`` growth steps and returns a :class:`StreamStatus`
    (``Decided`` = gap < threshold, sticky, checked after every step; ``Idle``;
    ``Stuck``; ``BudgetUsed``).  Feed, ``run_to_idle``, next round reproduces
    ``decode_batch``.
    """

    def __init__(self, est: "PGE", core: Any):
        self._est = est
        self._core = core
        self._word_bits = [est.model.round_dets(r).size for r in range(est.total_rounds)]

    def begin(self) -> None:
        """Start the next shot."""
        self._core.begin()

    def feed_round(self, word: np.ndarray) -> None:
        """The next round's word arrived: bool/0-1 over the round's detectors, or packed uint8."""
        r = self._core.round + 1
        if r >= self._est.total_rounds:
            raise ValueError("every round of the shot has arrived")
        word = np.asarray(word)
        n = self._word_bits[r]
        if word.dtype != np.uint8 or word.size != (n + 7) // 8 or word.size == n:
            if word.size != n:
                raise ValueError(f"round {r} has {n} detectors; got {word.size} values")
            word = np.packbits(word.astype(bool), bitorder="little")
        self._core.feed_round(np.ascontiguousarray(word.ravel()))

    def step(self, budget: int = 1) -> StreamStatus:
        """At most ``budget`` growth steps; returns as soon as decided or idle."""
        return self._core.step(int(budget))

    def run_to_idle(self) -> StreamStatus:
        """Grow until Idle, Decided or Stuck (batch pacing of one round)."""
        while True:
            st = self._core.step(1 << 30)
            if st != StreamStatus.BudgetUsed:
                return st

    round = property(lambda self: self._core.round, doc="last round fed (-1 before the first)")
    n_steps = property(lambda self: self._core.n_steps, doc="growth steps done in this shot")
    decided = property(lambda self: self._core.decided)
    decision_round = property(lambda self: self._core.decision_round)
    decision_step = property(lambda self: self._core.decision_step)
    stuck = property(lambda self: self._core.stuck)
    rejected = property(lambda self: self._core.rejected, doc="hardware N_L > 0 flag (or stuck)")
    first_round_le = property(lambda self: self._core.first_round_le)
    gap = property(lambda self: self._core.gap, doc="current block gap")
    gap_per_obs = property(lambda self: self._core.gap_per_obs)

    def result(self) -> dict[str, Any]:
        """One :class:`BatchResult` row plus rejected, first_round_le, round, n_steps,
        decided, decision_round, decision_step and the stats dict."""
        return self._core.result()

    def state(self) -> dict[str, Any]:
        """Read-only snapshot: ``clusters`` (valid, paused, unblock_round, overgrow_budget
        (-1 until explained), seed, n_faults, gap, dets, boundary, faults if recorded),
        ``owner`` (cluster id per detector, -1 = none), ``null_vectors`` (if recorded:
        cluster, round, flip, weight, faults), round, n_steps."""
        return self._core.snapshot()


class ThreadedStream:
    """Engine on its own thread (see :meth:`PGE.stream` with ``threaded=True``).

    ``begin()`` / ``feed_round(word)`` return at once (block only on a full input
    queue); the engine finishes a shot at its decision or when idle after the last
    round and drops later rounds of a decided shot (``feed_round`` then returns
    False).  Results in shot order via ``next_result()`` / ``results()`` or the
    ``on_result`` callback (engine thread: keep it short, never raise), each with
    ``t_begin``, ``t_last_round`` (< 0 if not pushed yet) and ``t_result`` in
    seconds since creation.  Timing dependent like the FPGA.  Use as a context
    manager or call ``close()``.
    """

    def __init__(self, est: "PGE", core: Any):
        self._est = est
        self._core = core
        self._per_obs = est.gap_type in ("binary", "prior_weight")
        self._word_bits = [est.model.round_dets(r).size for r in range(est.total_rounds)]

    def __enter__(self) -> "ThreadedStream":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def begin(self) -> int:
        """Start the next shot; returns its id.  Every round of the previous shot must have been fed."""
        return self._core.begin()

    def feed_round(self, word: np.ndarray) -> bool:
        """Push the next round (bool/0-1 over the round's detectors, or packed uint8).
        Returns False when the engine has already decided this shot."""
        r = self._core.rounds_fed
        if r >= self._est.total_rounds:
            raise ValueError("every round of the shot has been fed")
        word = np.asarray(word)
        n = self._word_bits[r]
        if word.dtype != np.uint8 or word.size != (n + 7) // 8 or word.size == n:
            if word.size != n:
                raise ValueError(f"round {r} has {n} detectors; got {word.size} values")
            word = np.packbits(word.astype(bool), bitorder="little")
        return self._core.feed_round(np.ascontiguousarray(word.ravel()))

    def feed_shot(self, words: list[np.ndarray]) -> int:
        """begin() + every round of one shot (stops once decided); returns the shot id."""
        if len(words) != self._est.total_rounds:
            raise ValueError(f"a shot has {self._est.total_rounds} rounds; got {len(words)}")
        sid = self.begin()
        for w in words:
            if not self.feed_round(w):
                break
        return sid

    def is_open(self, shot: int) -> bool:
        """The engine has not decided this shot yet."""
        return self._core.is_open(int(shot))

    def next_result(self, timeout: float | None = None) -> dict[str, Any] | None:
        """Next finished shot, or None after ``timeout`` seconds (None = wait, 0 = poll)."""
        return self._core.next_result(-1.0 if timeout is None else float(timeout), self._per_obs)

    def results(self) -> list[dict[str, Any]]:
        """Every finished shot not taken yet, in shot order (does not wait)."""
        return self._core.results(self._per_obs)

    def wait_idle(self, timeout: float | None = None, poll: float = 1e-4) -> bool:
        """Wait until every pushed round has been worked through and the engine sleeps
        (a producer that waits for this before the next round reproduces ``decode_batch``
        exactly).  Returns False on timeout."""
        t_end = None if timeout is None else time.monotonic() + timeout
        while not self._core.idle:
            if self._core.closed:
                return False
            if t_end is not None and time.monotonic() >= t_end:
                return False
            time.sleep(poll)
        return True

    begun = property(lambda self: self._core.begun, doc="shots begun so far")
    pending = property(lambda self: self._core.pending, doc="shots begun but not finished")
    idle = property(lambda self: self._core.idle, doc="nothing queued and the engine asleep")
    closed = property(lambda self: self._core.closed)

    def close(self) -> None:
        """Stop the engine thread (unfinished shots are abandoned)."""
        self._core.close()


class PGE:
    """Prior Gap Estimator for one detector error model.

    dem: a :class:`Model` or anything :func:`pge.load_model` accepts.
    over_grow_step: growth steps after a cluster first explains its syndrome (strictness).
    bits_per_step: faults absorbed per step.
    gap_type: ``"prior_weight"`` (default), ``"binary"`` (hardware GapCheck rule: reject at
        the first logical-flipping null vector), ``fault_prior_weight``, ``fault_virtual_weight``,
        ``num_check``, ``num_fault``.
    aggregate, normalize: fold over clusters (``min`` / ``max`` / ``sum``) and the 1/sqrt(n) normalisation.
    quant, decompose, cluster_weights: forwarded to :func:`pge.load_model` when ``dem`` is not a Model.
    """

    def __init__(self, dem: Any, *, over_grow_step: int = 0, bits_per_step: int = 1,
                 gap_type: str = "prior_weight", aggregate: str = "min", normalize: bool = False,
                 quant: Quant | tuple | None = None, decompose: bool = False, cluster_weights: str = "real"):
        self.model: Model = dem if isinstance(dem, Model) else load_model(
            dem, quant, decompose=decompose, cluster_weights=cluster_weights)
        if gap_type not in GapType.__members__:
            raise ValueError(f"unknown gap_type {gap_type!r}; expected one of {list(GapType.__members__)}")
        if aggregate not in _AGGREGATES:
            raise ValueError(f"unknown aggregate {aggregate!r}; expected min, max or sum")
        self.over_grow_step = int(over_grow_step)
        self.bits_per_step = int(bits_per_step)
        self.gap_type = gap_type
        self.aggregate = aggregate
        self.normalize = bool(normalize)

    @property
    def n_det(self) -> int:
        return self.model.n_det

    @property
    def n_obs(self) -> int:
        return self.model.n_obs

    @property
    def total_rounds(self) -> int:
        return self.model.total_rounds

    def split_rounds(self, dets: np.ndarray) -> list[np.ndarray]:
        """Whole shots -> one (shots, bytes) uint8 array per round; bit i of round r's
        word is detector ``model.round_dets(r)[i]`` (little-endian, as stim)."""
        packed = pack_detectors(dets, self.n_det)
        bits = np.unpackbits(packed, axis=1, bitorder="little")[:, :self.n_det]
        return [np.packbits(bits[:, self.model.round_dets(r)], axis=1, bitorder="little")
                for r in range(self.total_rounds)]

    def _rule(self) -> GapRule:
        r = GapRule()
        r.gap_type = GapType.__members__[self.gap_type]
        r.aggregate = _AGGREGATES[self.aggregate]
        r.normalize = self.normalize
        return r

    def stream(self, threshold: float | None = None, *, threaded: bool = False,
               record_faults: bool = False, record_null: bool = False, queue_rounds: int = 4096,
               on_result: Any = None) -> "Stream | ThreadedStream":
        """A cooperative :class:`Stream` or, with ``threaded=True``, a :class:`ThreadedStream`.

        threshold: decided once gap < threshold; None = never early, except binary (default 0.0).
        record_faults, record_null: cooperative only, for :meth:`Stream.state`.
        queue_rounds, on_result: threaded only, input queue capacity and the result callback.
        """
        if threshold is None:
            threshold = 0.0 if self.gap_type == "binary" else float("nan")
        fixed = self.model.quant.quantized
        if threaded:
            if record_faults or record_null:
                raise ValueError("record_faults / record_null are only available on the cooperative stream")
            cls = _core.ThreadedStreamFixed if fixed else _core.ThreadedStreamFloat
            core = cls(self.model, self.over_grow_step, self.bits_per_step, self._rule(),
                       float(threshold), int(queue_rounds), on_result)
            return ThreadedStream(self, core)
        cls = _core.StreamFixed if fixed else _core.StreamFloat
        core = cls(self.model, self.over_grow_step, self.bits_per_step, self._rule(),
                   float(threshold), record_faults, record_null)
        return Stream(self, core)

    def simulate_schedule(self, dets: np.ndarray, arrival: float | np.ndarray, *,
                          threshold: float | None = None, threads: int = 0) -> ScheduleResult:
        """Arrival-schedule simulation (software twin of the hardware's pge_batch), time in growth steps.

        ``arrival``: a period (round r at ``r * period``) or one non-decreasing time per round.
        Every arrived round is fed before each step; a shot ends at the decision (threshold
        default as :meth:`stream`) or when idle after the last round.
        """
        if threshold is None:
            threshold = 0.0 if self.gap_type == "binary" else float("nan")
        arr = np.asarray(arrival)
        if arr.ndim == 0:
            arr = np.arange(self.total_rounds) * float(arr)
        arr = np.asarray(np.ceil(arr), dtype=np.int64)
        if arr.shape != (self.total_rounds,):
            raise ValueError(f"arrival must be a period or have shape ({self.total_rounds},)")
        packed = pack_detectors(dets, self.n_det)
        o = _core.ScheduleOptions()
        o.over_grow_step = self.over_grow_step
        o.bits_per_step = self.bits_per_step
        o.gap_type = GapType.__members__[self.gap_type]
        o.aggregate = _AGGREGATES[self.aggregate]
        o.normalize = self.normalize
        o.threshold = float(threshold)
        o.arrival = [int(a) for a in arr]
        o.threads = int(threads)
        d = _core.simulate_schedule(self.model, packed, o)
        return ScheduleResult(gap=d["gap"], gap_per_obs=d.get("gap_per_obs"), rejected=d["rejected"],
                              stuck=d["stuck"], decided=d["decided"], decision_round=d["decision_round"],
                              rounds_fed=d["rounds_fed"], end_step=d["end_step"], after_last=d["after_last"],
                              n_steps=d["n_steps"], first_round_le=d["first_round_le"],
                              n_null_logical=d["n_null_logical"], arrival=arr)

    def _options(self, **kw) -> BatchOptions:
        o = BatchOptions()
        o.over_grow_step = self.over_grow_step
        o.bits_per_step = self.bits_per_step
        o.gap_type = GapType.__members__[self.gap_type]
        o.aggregate = _AGGREGATES[self.aggregate]
        o.normalize = self.normalize
        for k, v in kw.items():
            setattr(o, k, v)
        return o

    def decode_batch(self, dets: np.ndarray, *, trajectory: bool = False, per_obs: bool = True,
                     stats: bool = False, null_vectors: str | bool | None = None,
                     threshold: float | None = None, early_stop: bool = False,
                     threads: int = 0) -> BatchResult:
        """Run every shot to the end (or to the threshold with ``early_stop``).

        ``dets``: (shots, n_det) bool, or stim's bit-packed (shots, ceil(n_det/8))
        uint8.  ``null_vectors``: None, ``"logical"`` (flipping vectors only) or
        ``"all"``.  ``threads``: OpenMP threads (0 = default).
        """
        if null_vectors not in _NULL_VECTORS:
            raise ValueError("null_vectors must be None, 'logical' or 'all'")
        packed = pack_detectors(dets, self.n_det)
        opt = self._options(trajectory=trajectory, per_obs=per_obs, stats=stats,
                            null_vectors=_NULL_VECTORS[null_vectors],
                            threshold=float("nan") if threshold is None else float(threshold),
                            early_stop=early_stop, threads=threads)
        d = _core.run_batch(self.model, packed, opt)
        nv = d.get("null_vectors")
        if nv is not None:
            nv = {k: v for k, v in nv.items() if k != "n_faults"}
        return BatchResult(
            gap=d["gap"], gap_per_obs=d.get("gap_per_obs"),
            n_null_logical=d["n_null_logical"], n_null_stab=d["n_null_stab"],
            n_null_logical_obs=d["n_null_logical_obs"],
            termination_round=d.get("termination_round"), stuck=d["stuck"],
            trajectory=d.get("trajectory"), trajectory_per_obs=d.get("trajectory_per_obs"),
            stats=d.get("stats"),
            null_vectors=NullVectors(**nv) if nv is not None else None,
        )

    def __repr__(self) -> str:
        return (f"PGE({self.model.summary()}, over_grow_step={self.over_grow_step}, "
                f"bits_per_step={self.bits_per_step}, gap_type={self.gap_type!r}, "
                f"aggregate={self.aggregate!r}, normalize={self.normalize})")
