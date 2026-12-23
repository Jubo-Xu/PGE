"""validate.py - check a compiled PGE artifact against the Python golden model.

Run by hand, never as part of a compile: it reads the artifact directory as
written (never re-runs CP-SAT), samples shots and runs the clustering engine.
The compiler's own structural checks live in partition.py / serializer.py.

The PGE is order sensitive: relabelling permutes detectors within a round and
so changes the clustering (statistically neutral; cross-round order is
invariant).  Hence two rules:
  Rule B  seed and tie-break in original index order using pi values: a pure
          renaming of the original-space run, asserted EXACTLY (gap, N_L,
          fault sets, cluster count, cluster ids).  Test instrument only.
  Rule A  seed in ascending pi, what the hardware does: statistics are
          reported, never asserted.
Rule B failing = the artifact or the permutation is wrong; Rule B passing while
Rule A diverges beyond statistics = the ordering rule is wrong.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import stim

# stim is used only to sample syndromes; no structure is derived from it.
_PGE_JIT = Path(__file__).resolve().parents[3] / "algorithms" / "pge_jit"
if str(_PGE_JIT) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT))

from clustering_jit_global_hardware import ClusteringJITGlobalHardware  # noqa: E402
from drivers.sync import run_sync                                      # noqa: E402


# --------------------------------------------------------------------------- #
# reading a compiled artifact back off disk
# --------------------------------------------------------------------------- #
@dataclass
class CircuitData:
    """Original-space circuit structures from ``json/circuit_data.json``
    (field names = what :func:`build_relabelled_pcm` reads)."""

    n_det:                 int
    n_fault:               int
    n_obs:                 int
    total_rounds:          int
    n_logical_check_nodes: int
    time_round_source:     str
    time_round:            list[int]
    fault_to_checks:       list[list[int]]
    prob:                  list[float]
    L_bits:                list[int]


@dataclass
class Artifact:
    """Everything read back from a compiled artifact directory; nothing is
    re-parsed or recomputed."""

    root:               Path
    manifest:           dict
    circuit:            CircuitData
    circuit_path:       Path      # the copied .stim, read only to sample shots
    relabel:            list[int]
    width:              int
    banks:              int
    ports_per_bank:     int
    max_depth:          int
    entry:              dict      # the memfile's own slot-layout spec
    mem_format:         str
    words:              list[int]         # raw packed words, as read
    fault_to_checks_pi: list[list[int]]   # DECODED from mem/, not recomputed


def _bits(n: int) -> int:
    """Bits needed to index ``n`` values, at least 1 (duplicated from
    serializer.py on purpose: no shared helper with the code under test)."""
    return max(1, (max(1, n) - 1).bit_length())


def _sample(circuit_path: Path, shots: int, seed: int) -> np.ndarray:
    """Sample detection events from the artifact's copied circuit (.stim or
    .dem, flattened); the only place the circuit is read."""
    if circuit_path.suffix == ".dem":
        dem = stim.DetectorErrorModel.from_file(str(circuit_path)).flattened()
    else:
        dem = stim.Circuit.from_file(str(circuit_path)).detector_error_model(
            flatten_loops=True, ignore_decomposition_failures=True)
    dets, _obs, _err = dem.compile_sampler(seed=seed).sample(
        shots=shots, bit_packed=False)
    return np.asarray(dets, dtype=np.uint8)


def _require(path: Path, what: str) -> Path:
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing — the artifact is incomplete.  Re-run the "
            f"compiler with a serializer that emits {what}."
        )
    return path


def _decode_fault_to_checks(words: list[int], entry: dict) -> list[list[int]]:
    """Decode packed words to per-fault pi index lists through the manifest's
    own ``entry`` spec (the memfile against its self-description)."""
    slots      = entry["slots"]
    slot_bits  = entry["slot_bits"]
    slot_mask  = (1 << slot_bits) - 1
    valid_mask = 1 << entry["valid_bit_pos"]
    ishift     = entry["index_bit_pos"]
    index_mask = (1 << entry["index_bits"]) - 1

    out: list[list[int]] = []
    for w in words:
        row: list[int] = []
        for i in range(slots):
            slot = (w >> (i * slot_bits)) & slot_mask
            if slot & valid_mask:
                row.append((slot >> ishift) & index_mask)
        out.append(row)
    return out


def load_artifact(root) -> Artifact:
    """Read a compiled artifact directory back off disk (the circuit is
    located, not read)."""
    root = Path(root)
    man_path = _require(root / "manifest.json", "manifest.json")
    manifest = json.loads(man_path.read_text())

    cd = json.loads(
        _require(root / "json" / "circuit_data.json",
                 "circuit_data.json").read_text())
    circuit = CircuitData(
        n_det=cd["n_det"], n_fault=cd["n_fault"], n_obs=cd["n_obs"],
        total_rounds=cd["total_rounds"],
        n_logical_check_nodes=cd["n_logical_check_nodes"],
        time_round_source=cd["time_round_source"],
        time_round=[int(t) for t in cd["time_round"]],
        fault_to_checks=[[int(c) for c in cs] for cs in cd["fault_to_checks"]],
        prob=[float(p) for p in cd["prob"]],
        L_bits=[int(b) for b in cd["L_bits"]],
    )

    # Resolved by name from the manifest, never by globbing.
    circuit_path = _require(root / manifest["circuit"],
                            f"a copy of {manifest['circuit']!r}")

    part       = manifest["partition"]
    mem_format = manifest["mem_format"]
    entry      = manifest["memories"]["fault_to_checks"]["entry"]

    mem_path = _require(root / "mem" / "fault_to_checks.mem",
                        "mem/fault_to_checks.mem")
    base  = {"bin": 2, "hex": 16}[mem_format]
    words = [int(tok, base) for tok in mem_path.read_text().split()]

    return Artifact(
        root=root, manifest=manifest, circuit=circuit,
        circuit_path=circuit_path,
        relabel=[int(x) for x in manifest["relabel"]],
        width=int(part["width"]), banks=int(part["banks"]),
        ports_per_bank=int(part["ports_per_bank"]),
        max_depth=int(part["max_depth"]),
        entry=entry, mem_format=mem_format, words=words,
        fault_to_checks_pi=_decode_fault_to_checks(words, entry),
    )


# --------------------------------------------------------------------------- #
# phase A: artifact fidelity
# --------------------------------------------------------------------------- #
def check_artifact_decode(art: Artifact) -> None:
    """The memfile says what circuit_data says, relabelled: word count and
    width as the entry spec claims, surplus slots zero, decoded indices equal
    pi(fault_to_checks) and obey the banking rule under bit-slice bank
    extraction (``pi & (B-1)``)."""
    c = art.circuit
    slot_bits, word_bits = art.entry["slot_bits"], art.entry["word_bits"]

    if len(art.words) != c.n_fault:
        raise AssertionError(
            f"memfile has {len(art.words)} words for {c.n_fault} faults")

    for j, w in enumerate(art.words):
        if w >> word_bits:
            raise AssertionError(
                f"fault {j}: word exceeds the declared {word_bits} bits")
        degree = len(c.fault_to_checks[j])
        if w >> (degree * slot_bits):
            raise AssertionError(
                f"fault {j}: bits set above its {degree} used slots; "
                f"surplus slots must be all-zero (valid = 0)")

    for j, (got, orig) in enumerate(zip(art.fault_to_checks_pi,
                                        c.fault_to_checks)):
        expected = sorted(art.relabel[x] for x in orig)
        if got != expected:
            raise AssertionError(
                f"fault {j}: memfile decodes to {got}, but circuit_data "
                f"relabels to {expected}")

        counts: dict[int, int] = {}
        for p in got:
            b = p & (art.banks - 1)
            counts[b] = counts.get(b, 0) + 1
            if counts[b] > art.ports_per_bank:
                raise AssertionError(
                    f"fault {j}: {counts[b]} checks in bank {b} "
                    f"(P={art.ports_per_bank}) under bit-slice extraction")


def check_manifest(art: Artifact) -> None:
    """Re-derive every number the manifest asserts, the ``entry`` spec
    included (load_artifact decodes through it)."""
    def eq(got, want, what):
        if got != want:
            raise AssertionError(f"{what}: manifest has {got}, expected {want}")

    c, m = art.circuit, art.manifest

    if art.banks < 1 or (art.banks & (art.banks - 1)):
        raise AssertionError(f"banks {art.banks} is not a power of two")
    eq(art.width, art.banks * art.max_depth, "width")

    if len(art.relabel) != c.n_det:
        raise AssertionError(
            f"relabel has {len(art.relabel)} entries for {c.n_det} detectors")
    if len(set(art.relabel)) != c.n_det:
        raise AssertionError("relabel is not injective")
    if not all(0 <= p < art.width for p in art.relabel):
        raise AssertionError(f"relabel has entries outside [0, {art.width})")

    eq(m["circuit_stats"]["n_det"],   c.n_det,   "circuit_stats.n_det")
    eq(m["circuit_stats"]["n_fault"], c.n_fault, "circuit_stats.n_fault")

    max_degree = max((len(x) for x in c.fault_to_checks), default=0)
    index_bits = _bits(art.width)
    e = art.entry
    eq(e["slots"],      max_degree,     "entry.slots")
    eq(e["index_bits"], index_bits,     "entry.index_bits")
    eq(e["slot_bits"],  1 + index_bits, "entry.slot_bits")
    eq(e["word_bits"],  e["slots"] * e["slot_bits"], "entry.word_bits")

    mems = m["memories"]
    f2c, mt = mems["fault_to_checks"], mems["M_T"]

    eq(f2c["indexed_by"], "fault",        "fault_to_checks.indexed_by")
    eq(f2c["banks"],      1,              "fault_to_checks.banks")
    eq(f2c["depth"],      c.n_fault,      "fault_to_checks.depth")
    eq(f2c["word_bits"],  e["word_bits"], "fault_to_checks.word_bits")

    eq(mt["indexed_by"], "check",       "M_T.indexed_by")
    eq(mt["banks"],      art.banks,     "M_T.banks")
    eq(mt["depth"],      art.max_depth, "M_T.depth")
    eq(mt["word_bits"],  art.width,     "M_T.word_bits")

    a = mt["addressing"]
    eq(a["bank_bits"],   art.banks.bit_length() - 1, "M_T.addressing.bank_bits")
    eq(a["offset_bits"], _bits(art.max_depth), "M_T.addressing.offset_bits")
    eq(a["index_bits"],  index_bits,           "M_T.addressing.index_bits")
    eq(a["bank_bits"] + a["offset_bits"], a["index_bits"],
       "M_T.addressing bank+offset")

    for name, mem in mems.items():
        eq(mem["total_bits"], mem["banks"] * mem["depth"] * mem["word_bits"],
           f"{name}.total_bits")
    eq(m["total_bits"], sum(x["total_bits"] for x in mems.values()),
       "total_bits")


# --------------------------------------------------------------------------- #
# the pi-space reference model
# --------------------------------------------------------------------------- #
@dataclass
class RelabelledPCM:
    """A pi-space parity-check model, duck-typed to the six attributes
    ``ClusteringJITHardware`` reads (H only for its shape; the adjacency is
    rebuilt from ``error_data``)."""

    H:            np.ndarray      # (width, n_fault)
    L:            np.ndarray      # (n_obs, n_fault); no detector axis
    error_data:   list[dict]      # {'prob', 'detectors'}; order = fault index
    time_round:   np.ndarray      # (width,); holes carry -1
    total_rounds: int
    n_logical_check_nodes: int = 0


def build_relabelled_pcm(parsed: CircuitData,
                         relabel: list[int],
                         width: int) -> RelabelledPCM:
    """Build the pi-space model the golden model runs on.

    Only detector-indexed data moves (H rows, the faults' detector sets,
    time_round); fault and observable ids are not relabelled, so fault sets
    compare across spaces with no mapping.  Holes (width - n_det slots) carry
    time_round = -1, which keeps them out of ``detectors_in_round``; no fault
    lists them, so they are inert everywhere else.  ``relabel = range(n_det)``
    with ``width = n_det`` reproduces the original space.
    """
    n_det, n_fault = parsed.n_det, parsed.n_fault

    if parsed.n_logical_check_nodes:
        raise ValueError(
            f"circuit has {parsed.n_logical_check_nodes} logical check nodes; "
            f"the v1 engine supports none"
        )
    if len(relabel) != n_det:
        raise ValueError(
            f"relabel has {len(relabel)} entries for {n_det} detectors")
    if len(set(relabel)) != n_det:
        raise ValueError("relabel is not injective")
    if not all(0 <= p < width for p in relabel):
        raise ValueError(f"relabel has entries outside [0, {width})")

    H = np.zeros((width, n_fault), dtype=np.uint8)
    for j, checks in enumerate(parsed.fault_to_checks):
        for c in checks:
            H[relabel[c], j] = 1

    L = np.zeros((parsed.n_obs, n_fault), dtype=np.uint8)
    for j, bits in enumerate(parsed.L_bits):
        for l in range(parsed.n_obs):
            if (bits >> l) & 1:
                L[l, j] = 1

    error_data = [
        {'prob': parsed.prob[j],
         'detectors': frozenset(relabel[c] for c in checks)}
        for j, checks in enumerate(parsed.fault_to_checks)
    ]

    # Holes keep -1.
    time_round = np.full(width, -1, dtype=np.int64)
    for c in range(n_det):
        time_round[relabel[c]] = parsed.time_round[c]

    return RelabelledPCM(H=H, L=L, error_data=error_data,
                         time_round=time_round,
                         total_rounds=parsed.total_rounds)


def permute_syndrome(syndrome, relabel: list[int], width: int) -> np.ndarray:
    """Scatter a syndrome into pi space: ``s_pi[pi(c)] = s[c]``, holes 0.
    One shot ``(n_det,)`` or a batch ``(shots, n_det)``; same rank back with
    the last axis widened to ``width``.  Injectivity of ``relabel`` is checked
    by :func:`build_relabelled_pcm`, not here."""
    s = np.asarray(syndrome, dtype=np.uint8)
    idx = np.asarray(relabel, dtype=np.intp)

    if s.shape[-1] != idx.shape[0]:
        raise ValueError(
            f"syndrome last axis is {s.shape[-1]} but relabel covers "
            f"{idx.shape[0]} detectors"
        )
    if idx.size and (idx.min() < 0 or idx.max() >= width):
        raise ValueError(
            f"relabel has entries outside [0, {width}): "
            f"min {idx.min()}, max {idx.max()}"
        )

    if s.ndim == 1:
        out = np.zeros(width, dtype=np.uint8)
        out[idx] = s
        return out
    if s.ndim == 2:
        out = np.zeros((s.shape[0], width), dtype=np.uint8)
        out[:, idx] = s
        return out
    raise ValueError(
        f"syndrome must be 1-D (n_det,) or 2-D (shots, n_det), "
        f"got shape {s.shape}"
    )


# --------------------------------------------------------------------------- #
# phase C: behaviour
# --------------------------------------------------------------------------- #
class RuleB(ClusteringJITGlobalHardware):
    """pi-space engine seeded in ORIGINAL detector order (test instrument,
    not hardware behaviour): ``detectors_in_round[t]`` is re-sorted by
    original index, which pins the seeding order, the creation-order cluster
    ids, the growth order and the winner of a contested fault, so the run is
    a pure renaming of the original-space run."""

    def __init__(self, pcm, unrelabel: dict[int, int]) -> None:
        super().__init__(pcm)
        self._unrelabel = unrelabel
        for r in range(len(self.detectors_in_round)):
            self.detectors_in_round[r].sort(
                key=lambda k: unrelabel.get(k, 1 << 30))

    def _init_each_cluster(self, seed):
        cl = super()._init_each_cluster(seed)
        if seed not in self._unrelabel:
            raise AssertionError(
                f"cluster seeded on pi index {seed}, which is a hole")
        return cl


def check_rule_b_equivalence(art: Artifact, shots: int = 50,
                             seed: int = 1234,
                             over_grow_step: int = 5,
                             bits_per_step: int = 4) -> dict:
    """Assert the Rule B pi-space run reproduces the original-space run
    exactly: binary gap, N_L, valid-cluster fault sets (faults are never
    relabelled), cluster count, cluster ids."""
    c = art.circuit
    pcm_o = build_relabelled_pcm(c, list(range(c.n_det)), c.n_det)
    pcm_p = build_relabelled_pcm(c, art.relabel, art.width)
    unrelabel = {p: i for i, p in enumerate(art.relabel)}

    dets = _sample(art.circuit_path, shots, seed)
    s_pi = permute_syndrome(np.asarray(dets, np.uint8), art.relabel, art.width)

    for i in range(shots):
        a = ClusteringJITGlobalHardware(pcm_o)
        b = RuleB(pcm_p, unrelabel)
        run_sync(a, np.asarray(dets[i], np.uint8),
                 over_grow_step=over_grow_step, bits_per_step=bits_per_step)
        run_sync(b, s_pi[i],
                 over_grow_step=over_grow_step, bits_per_step=bits_per_step)

        def fail(what, x, y):
            raise AssertionError(f"shot {i}: {what} differs — {x!r} vs {y!r}")

        ga, gb = a.compute_gap('binary'), b.compute_gap('binary')
        if ga != gb:
            fail("binary gap", ga, gb)
        if a.engine.N_L != b.engine.N_L:
            fail("N_L", a.engine.N_L, b.engine.N_L)
        if len(a.clusters) != len(b.clusters):
            fail("cluster count", len(a.clusters), len(b.clusters))

        pa = sorted(sorted(x.fault_nodes) for x in a.clusters
                    if x.active and x.valid)
        pb = sorted(sorted(x.fault_nodes) for x in b.clusters
                    if x.active and x.valid)
        if pa != pb:
            if len(pa) != len(pb):
                fail("valid-cluster count", len(pa), len(pb))
            bad = next(k for k, (u, v) in enumerate(zip(pa, pb)) if u != v)
            fail(f"valid-cluster fault sets (first at index {bad})",
                 pa[bad], pb[bad])

        a.get_active_valid_clusters()
        b.get_active_valid_clusters()
        ka = sorted(a.active_valid_clusters)
        kb = sorted(b.active_valid_clusters)
        if ka != kb:
            fail("cluster ids", ka, kb)

    return {"shots": shots, "seed": seed,
            "over_grow_step": over_grow_step, "bits_per_step": bits_per_step}


def check_determinism(art: Artifact, shots: int = 20, seed: int = 4321,
                      over_grow_step: int = 5,
                      bits_per_step: int = 4) -> dict:
    """Same shots twice through Rule A must give identical results, and the
    shared RelabelledPCM must be unchanged afterwards (the engine must not
    mutate its input)."""
    c = art.circuit
    pcm = build_relabelled_pcm(c, art.relabel, art.width)
    before = (pcm.H.copy(), pcm.L.copy(), pcm.time_round.copy(),
              [(e['prob'], e['detectors']) for e in pcm.error_data])

    dets = _sample(art.circuit_path, shots, seed)
    s_pi = permute_syndrome(np.asarray(dets, np.uint8), art.relabel, art.width)

    def run_all():
        out = []
        for i in range(shots):
            e = ClusteringJITGlobalHardware(pcm)
            run_sync(e, s_pi[i], over_grow_step=over_grow_step,
                     bits_per_step=bits_per_step)
            e.get_active_valid_clusters()
            out.append((
                e.compute_gap('binary'), e.engine.N_L, len(e.clusters),
                sorted(sorted(x.fault_nodes) for x in e.clusters
                       if x.active and x.valid),
                sorted(e.active_valid_clusters),
            ))
        return out

    for i, (x, y) in enumerate(zip(run_all(), run_all())):
        if x != y:
            raise AssertionError(
                f"shot {i}: Rule A is not reproducible — {x!r} vs {y!r}")

    if not np.array_equal(pcm.H, before[0]):
        raise AssertionError("the engine mutated pcm.H")
    if not np.array_equal(pcm.L, before[1]):
        raise AssertionError("the engine mutated pcm.L")
    if not np.array_equal(pcm.time_round, before[2]):
        raise AssertionError("the engine mutated pcm.time_round")
    if [(e['prob'], e['detectors']) for e in pcm.error_data] != before[3]:
        raise AssertionError("the engine mutated pcm.error_data")

    return {"shots": shots, "seed": seed}


def _exact_symmetry_p(n01: int, n10: int) -> float:
    """Two-sided exact binomial test that discordant pairs split evenly."""
    d = n01 + n10
    if d == 0:
        return 1.0
    k = min(n01, n10)
    return min(1.0, 2.0 * sum(math.comb(d, i) for i in range(k + 1)) / 2 ** d)


def rule_a_statistics(art: Artifact, shots: int = 400, seed: int = 555,
                      relabel: list[int] | None = None,
                      width: int | None = None,
                      label: str = "CP-SAT pi",
                      over_grow_step: int = 5,
                      bits_per_step: int = 4) -> dict:
    """Compare Rule A (ascending pi, what the hardware does) against the
    original space statistically; counts returned, never asserted.  Paired
    runs, so the statistic is the split of the discordant shots (n01 / n10,
    exact symmetry test); ~2000-4500 shots are needed for any power.
    ``relabel`` / ``width`` default to the artifact's; a random permutation
    gives an independent control."""
    c = art.circuit
    if relabel is None:
        relabel, width = art.relabel, art.width
    elif width is None:
        width = max(relabel) + 1

    pcm_o = build_relabelled_pcm(c, list(range(c.n_det)), c.n_det)
    pcm_p = build_relabelled_pcm(c, relabel, width)

    dets = _sample(art.circuit_path, shots, seed)
    s_pi = permute_syndrome(np.asarray(dets, np.uint8), relabel, width)

    ga, gb = [], []
    for i in range(shots):
        a = ClusteringJITGlobalHardware(pcm_o)
        b = ClusteringJITGlobalHardware(pcm_p)
        run_sync(a, np.asarray(dets[i], np.uint8),
                 over_grow_step=over_grow_step, bits_per_step=bits_per_step)
        run_sync(b, s_pi[i],
                 over_grow_step=over_grow_step, bits_per_step=bits_per_step)
        ga.append(a.compute_gap('binary'))
        gb.append(b.compute_gap('binary'))

    ga, gb = np.array(ga), np.array(gb)
    rej_a, rej_b = (ga == -np.inf), (gb == -np.inf)
    n01 = int(np.sum(~rej_a & rej_b))     # orig accepts, pi rejects
    n10 = int(np.sum(rej_a & ~rej_b))     # orig rejects, pi accepts

    return {
        "label":       label,
        "shots":       shots,
        "seed":        seed,
        "reject_orig": float(rej_a.mean()),
        "reject_pi":   float(rej_b.mean()),
        "gap_differs": int(np.sum(ga != gb)),
        "n01":         n01,
        "n10":         n10,
        "discordant":  n01 + n10,
        "symmetry_p":  _exact_symmetry_p(n01, n10),
    }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Validate a compiled PGE artifact against the Python "
                    "golden model.  Run by hand; never part of a compile.")
    ap.add_argument("artifact",
                    help="artifact directory, e.g. results/<config>__<circuit>")
    ap.add_argument("--shots", type=int, default=50,
                    help="shots for the exact Rule B check (default 50)")
    ap.add_argument("--determinism-shots", type=int, default=20,
                    help="shots for the reproducibility check (default 20)")
    ap.add_argument("--stats-shots", type=int, default=0,
                    help="shots for the Rule A statistics; 0 skips them.  "
                         "Thousands are needed before the symmetry test has "
                         "any power — see rule_a_statistics.")
    ap.add_argument("--random-control", action="store_true",
                    help="also run the statistics against a random "
                         "relabelling, making the neutrality claim about "
                         "ordering in general rather than about this one pi")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--over-grow-step", type=int, default=5)
    ap.add_argument("--bits-per-step", type=int, default=4)
    args = ap.parse_args(argv)

    try:
        art = load_artifact(args.artifact)
    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"cannot load artifact: {e}")
        return 2

    c = art.circuit
    print(f"artifact   {art.root}")
    print(f"circuit    {art.circuit_path.name}")
    print(f"           {c.n_det} detectors, {c.n_fault} faults, "
          f"{c.total_rounds} rounds, time_round from {c.time_round_source}")
    print(f"partition  B={art.banks} P={art.ports_per_bank} "
          f"depth={art.max_depth} width={art.width}\n")

    run_kw = dict(over_grow_step=args.over_grow_step,
                  bits_per_step=args.bits_per_step)

    # Cheapest first.
    checks = [
        ("artifact decode", check_artifact_decode, {}),
        ("manifest",        check_manifest,        {}),
        ("Rule B exact",    check_rule_b_equivalence,
         dict(shots=args.shots, seed=args.seed, **run_kw)),
        ("determinism",     check_determinism,
         dict(shots=args.determinism_shots, seed=args.seed + 1, **run_kw)),
    ]
    for name, fn, kw in checks:
        t = time.perf_counter()
        try:
            fn(art, **kw)
        except AssertionError as e:
            print(f"  FAIL  {name}\n        {e}")
            return 1
        shots = f"{kw['shots']} shots" if "shots" in kw else ""
        print(f"  ok    {name:16s} {shots:11s} "
              f"({time.perf_counter() - t:5.1f}s)")

    if args.stats_shots:
        print(f"\nRule A statistics, {args.stats_shots} shots "
              f"— REPORTED, not asserted:")
        rows = [rule_a_statistics(art, shots=args.stats_shots,
                                  seed=args.seed, **run_kw)]
        if args.random_control:
            rng = np.random.default_rng(args.seed)
            rows.append(rule_a_statistics(
                art, shots=args.stats_shots, seed=args.seed,
                relabel=[int(x) for x in rng.permutation(c.n_det)],
                width=c.n_det, label="random control", **run_kw))

        print(f"  {'':16s}{'rej orig':>10s}{'rej pi':>9s}{'differ':>8s}"
              f"{'n01':>6s}{'n10':>6s}{'sym p':>8s}")
        for r in rows:
            print(f"  {r['label']:16s}{r['reject_orig']:>9.2%}"
                  f"{r['reject_pi']:>9.2%}{r['gap_differs']:>8d}"
                  f"{r['n01']:>6d}{r['n10']:>6d}{r['symmetry_p']:>8.3f}")
        if rows[0]["discordant"] < 30:
            print(f"\n  NOTE: only {rows[0]['discordant']} discordant pairs — "
                  f"too few to certify neutrality.\n"
                  f"        Raise --stats-shots (roughly 2000-4500 gives "
                  f"50-100 pairs).")

    print("\nall checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
