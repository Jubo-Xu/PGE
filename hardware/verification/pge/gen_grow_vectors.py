#!/usr/bin/env python3
"""gen_grow_vectors.py - test vectors for the PGE grow block (Grow).

Runs the golden model (ClusteringJITGlobalHardware, relabelled space, rebuilt
from the table set's manifest, dem and config) on sampled shots and records
every operation the sequencer would issue to Grow with what Grow must answer:
  shot_reset   one per shot
  seed         check, slot
  step         slot, round, syndrome (rounds <= current), prev_cluster_valid,
               paused / unpause_round bus; the winners in order (found, fault,
               vw, absorb) plus the empty winner when fewer than m were found;
               the done outputs (sent, cluster_valid, n_logical,
               merged_clusters, pause_req, pause_round); with --state the
               tables after the step (has_available, owned_checks, owner slot
               per check, the grown slot's row, dp)
  round_word   per shot, total_rounds lines: the syndrome bits of that round
Per-beat c_idx is not recorded: only the partner union per step is defined to
agree with the hardware (see grow.hpp).  Asserted on the model: prev_cluster_valid
== the last verdict recorded for that slot; the stuck guard never fires.

Output: one directory of binary grow_<name>.mem files (one value per line,
MSB first) + manifest.json with line counts.

Usage (basic_quantum env):
    gen_grow_vectors.py --tables <table set dir> --out-dir DIR [--shots N]
                        [--seed S] [--over-grow 5] [--bps m] [--state]
    gen_grow_vectors.py --check <vectors dir>     # regenerate and compare
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import stim

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
for p in (_HERE, os.path.join(_REPO, "hardware", "compiler", "pge"),
          os.path.join(_REPO, "algorithms", "pge_jit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import QuantSpec                                            # noqa: E402
from grow_tables import quant_config                                    # noqa: E402
from parser import parse                                                # noqa: E402
from validate import build_relabelled_pcm, permute_syndrome             # noqa: E402
from clustering_jit_global_hardware import ClusteringJITGlobalHardware  # noqa: E402
from drivers.sync import run_sync                                       # noqa: E402

N_LOGICAL_BITS = 16


def bits(value: int, width: int) -> str:
    if value < 0 or value >> width:
        raise ValueError(f"value {value} does not fit {width} bits")
    return format(value, f"0{width}b")


def clog2(n: int) -> int:
    b = 0
    while (1 << b) < n:
        b += 1
    return max(1, b)


# ---------------------------------------------------------------------------
# the recording model
# ---------------------------------------------------------------------------
class Recording(ClusteringJITGlobalHardware):
    """Golden model that records every sequencer-visible operation."""

    def __init__(self, pcm, quant, slot_bits: int, record_state: bool):
        super().__init__(pcm, quant=quant)
        self.slot_bits = slot_bits
        self.C = 1 << slot_bits
        self.record_state = record_state
        self.ops: list[dict] = []
        self._last_verdict: dict[int, bool] = {}
        self._cur: dict | None = None
        if self.max_clusters > self.C:
            raise ValueError(f"max_clusters {self.max_clusters} > C {self.C}")

    # --- shot ---
    def begin_shot(self, **kw):
        super().begin_shot(**kw)
        self.ops.append({"kind": 0})
        self._last_verdict = {}

    # --- seed ---
    def _init_each_cluster(self, seed: int):
        cl = super()._init_each_cluster(seed)
        self.ops.append({"kind": 1, "check": int(seed), "slot": int(cl.slot_id)})
        self._last_verdict[cl.slot_id] = False
        return cl

    # --- the pieces of a step ---
    def _select_candidates(self, cl):
        selected = super()._select_candidates(cl)
        if self._cur is not None:
            self._cur["selected"] = [(int(vw), int(j)) for vw, j in selected]
        return selected

    def _commit_batch(self, cl, merge_set, faults):
        if self._cur is not None:
            m = 0
            for o in merge_set:
                m |= 1 << o.slot_id
            self._cur["merged"] = m
        return super()._commit_batch(cl, merge_set, faults)

    def _pause_until(self, cl, unblock_round: int):
        if self._cur is not None:
            self._cur["pause_req"] = True
            self._cur["pause_round"] = int(unblock_round)
        super()._pause_until(cl, unblock_round)

    def _grow_one_step(self, cl):
        g = int(cl.slot_id)
        rec: dict = {"kind": 2, "slot": g, "round": int(self.current_round),
                     "merged": 0, "pause_req": False, "pause_round": 0,
                     "selected": []}
        syn = 0
        for pi in range(self.width):
            if self.syndrome[pi] and 0 <= self.time_round[pi] <= self.current_round:
                syn |= 1 << pi
        rec["syndrome"] = syn
        prev = bool(self._cluster_syndrome_valid(cl))
        assert prev == self._last_verdict.get(g, False), (
            f"slot {g}: live syndrome validity {prev} != stored verdict "
            f"{self._last_verdict.get(g)}")
        rec["prev_valid"] = prev
        paused = 0
        unpause = [0] * self.C
        for o in self.clusters:
            if o.active and o.paused:
                paused |= 1 << o.slot_id
                unpause[o.slot_id] = int(o.unblock_round)
        rec["paused"] = paused
        rec["unpause"] = unpause

        self._cur = rec
        try:
            cl2 = super()._grow_one_step(cl)
        except RuntimeError as e:
            raise RuntimeError(f"model stuck guard fired on a sampled shot: {e}")
        self._cur = None
        assert cl2 is cl, "the survivor must be the grown cluster"

        winners = []
        for vw, j in rec["selected"]:
            absorb = int(self.ready_round[j]) <= rec["round"]
            winners.append({"found": True, "fault": j, "vw": vw, "absorb": absorb})
        if len(winners) < self.bits_per_step:
            winners.append({"found": False, "fault": 0, "vw": 0, "absorb": False})
        rec["winners"] = winners
        sent = any(w["absorb"] for w in winners)
        rec["sent"] = sent
        rec["cluster_valid"] = bool(self.engine.is_valid(g)) if sent else prev
        self._last_verdict[g] = rec["cluster_valid"]
        rec["n_logical"] = int(self.engine.N_L)

        if self.record_state:
            ha = ow = row = 0
            owner = [0] * self.width
            for pi in range(self.width):
                if self.avail_mask[pi]:
                    ha |= 1 << pi
                o = self.global_check_membership[pi]
                if o is not None:
                    ow |= 1 << pi
                    owner[pi] = int(o.slot_id)
            for pi in cl.check_nodes:
                row |= 1 << pi
            rec["st_has_available"] = ha
            rec["st_owned"] = ow
            rec["st_owner"] = owner
            rec["st_row"] = row
            rec["st_dp"] = [int(v) for v in self.dp]
        self.ops.append(rec)
        return cl2


# ---------------------------------------------------------------------------
# build
# ---------------------------------------------------------------------------
def build(tables_dir: str, shots: int, seed: int, over_grow: int,
          bps: int | None, record_state: bool) -> tuple[dict, dict[str, list[str]]]:
    with open(os.path.join(tables_dir, "manifest.json")) as fh:
        tman = json.load(fh)
    with open(os.path.join(tables_dir, tman["config"])) as fh:
        cfg = json.load(fh)
    circuit = os.path.join(tables_dir, tman["circuit"])
    part = tman["partition"]
    width, banks = int(part["width"]), int(part["banks"])
    relabel = [int(x) for x in tman["relabel"]]
    m = int(bps) if bps else int(tman["engine"]["max_bits_per_step"])
    slot_bits = clog2(int(tman["engine"]["max_clusters"]))
    vw_bits = int(tman["engine"]["quant"]["vw_bits"])
    round_bits = int(tman["memories"]["fault_info"]["entry"]["round_bits"])
    n_obs = int(tman["circuit_stats"]["n_obs"])

    parsed = parse(circuit)
    quant = quant_config(QuantSpec(**cfg["quant"]))
    pcm = build_relabelled_pcm(parsed, relabel, width)
    model = Recording(pcm, quant, slot_bits, record_state)

    if circuit.endswith(".stim"):
        dem = stim.Circuit.from_file(circuit).detector_error_model(decompose_errors=False)
    else:
        dem = stim.DetectorErrorModel.from_file(circuit)
    dets = dem.compile_sampler(seed=seed).sample(shots=shots, bit_packed=False)[0]
    s_pi = permute_syndrome(np.asarray(dets, np.uint8), relabel, width)
    for i in range(shots):
        run_sync(model, s_pi[i], over_grow_step=over_grow, bits_per_step=m)

    C = 1 << slot_bits
    fid_bits = clog2(parsed.n_fault)
    files: dict[str, list[str]] = {name: [] for name in (
        "ops", "seed_check", "seed_slot",
        "step_slot", "step_round", "step_syndrome", "step_prev_valid",
        "step_paused", "step_unpause_round", "step_n_winners",
        "winner_found", "winner_fault", "winner_vw", "winner_absorb",
        "exp_sent", "exp_cluster_valid", "exp_n_logical", "exp_merged",
        "exp_pause_req", "exp_pause_round")}
    if record_state:
        for name in ("st_has_available", "st_owned", "st_owner", "st_cluster_row", "st_dp"):
            files[name] = []

    # one W-bit word per (shot, round): the syndrome restricted to that round
    T = int(model._total_rounds)
    files["round_word"] = []
    for i in range(shots):
        for r in range(T):
            word = 0
            for pi in range(width):
                if s_pi[i][pi] and int(model.time_round[pi]) == r:
                    word |= 1 << pi
            files["round_word"].append(bits(word, width))

    index_bits = clog2(width)
    n_steps = n_seeds = n_shots = n_winners = 0
    for op in model.ops:
        files["ops"].append(bits(op["kind"], 2))
        if op["kind"] == 0:
            n_shots += 1
        elif op["kind"] == 1:
            n_seeds += 1
            files["seed_check"].append(bits(op["check"], index_bits))
            files["seed_slot"].append(bits(op["slot"], slot_bits))
        else:
            n_steps += 1
            acc = 0
            for r in range(op["round"] + 1):
                acc |= int(files["round_word"][(n_shots - 1) * T + r], 2)
            assert acc == op["syndrome"], (
                f"shot {n_shots - 1}: step syndrome != OR of round words 0..{op['round']}")
            files["step_slot"].append(bits(op["slot"], slot_bits))
            files["step_round"].append(bits(op["round"], round_bits))
            files["step_syndrome"].append(bits(op["syndrome"], width))
            files["step_prev_valid"].append(bits(int(op["prev_valid"]), 1))
            files["step_paused"].append(bits(op["paused"], C))
            files["step_unpause_round"].append(
                "".join(bits(op["unpause"][c], round_bits) for c in reversed(range(C))))
            files["step_n_winners"].append(bits(len(op["winners"]), clog2(m + 1)))
            for w in op["winners"]:
                n_winners += 1
                files["winner_found"].append(bits(int(w["found"]), 1))
                files["winner_fault"].append(bits(w["fault"], fid_bits))
                files["winner_vw"].append(bits(w["vw"], vw_bits))
                files["winner_absorb"].append(bits(int(w["absorb"]), 1))
            files["exp_sent"].append(bits(int(op["sent"]), 1))
            files["exp_cluster_valid"].append(bits(int(op["cluster_valid"]), 1))
            files["exp_n_logical"].append(bits(op["n_logical"], N_LOGICAL_BITS))
            files["exp_merged"].append(bits(op["merged"], C))
            files["exp_pause_req"].append(bits(int(op["pause_req"]), 1))
            files["exp_pause_round"].append(bits(op["pause_round"], round_bits))
            if record_state:
                files["st_has_available"].append(bits(op["st_has_available"], width))
                files["st_owned"].append(bits(op["st_owned"], width))
                files["st_owner"].append(
                    "".join(bits(op["st_owner"][pi], slot_bits) for pi in reversed(range(width))))
                files["st_cluster_row"].append(bits(op["st_row"], width))
                files["st_dp"].append(
                    "".join(bits(op["st_dp"][pi], vw_bits) for pi in reversed(range(width))))

    manifest = {
        "tables":        os.path.basename(os.path.normpath(tables_dir)),
        "mem_format":    "bin",
        "width":         width,
        "banks":         banks,
        "m":             m,
        "slot_bits":     slot_bits,
        "n_obs":         n_obs,
        "round_bits":    round_bits,
        "total_rounds":  T,
        "vw_bits":       vw_bits,
        "fid_bits":      fid_bits,
        "index_bits":    index_bits,
        "n_logical_bits": N_LOGICAL_BITS,
        "shots":         shots,
        "seed":          seed,
        "over_grow":     over_grow,
        "state":         record_state,
        "n_ops":         len(model.ops),
        "n_shots":       n_shots,
        "n_seeds":       n_seeds,
        "n_steps":       n_steps,
        "n_winners":     n_winners,
        "file_line_counts": {name: len(lines) for name, lines in sorted(files.items())},
    }
    return manifest, files


def write(out_dir: str, manifest: dict, files: dict[str, list[str]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, lines in files.items():
        with open(os.path.join(out_dir, "grow_" + name + ".mem"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")


def check(vectors_dir: str, tables_root: str) -> bool:
    with open(os.path.join(vectors_dir, "manifest.json")) as fh:
        stored = json.load(fh)
    manifest, files = build(os.path.join(tables_root, stored["tables"]), stored["shots"],
                            stored["seed"], stored["over_grow"], stored["m"], stored["state"])
    ok = True
    for name, lines in files.items():
        with open(os.path.join(vectors_dir, "grow_" + name + ".mem")) as fh:
            disk = fh.read().split("\n")[:-1]
        if disk != lines:
            print(f"grow_{name}.mem differs from the model")
            ok = False
    if stored["file_line_counts"] != manifest["file_line_counts"]:
        print("manifest line counts differ")
        ok = False
    return ok


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", help="table set directory (manifest.json, dem, config)")
    ap.add_argument("--out-dir")
    ap.add_argument("--shots", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--over-grow", type=int, default=5)
    ap.add_argument("--bps", type=int, default=None, help="default: the table set's m")
    ap.add_argument("--state", action="store_true", help="record the tables after every step")
    ap.add_argument("--check", metavar="VECTORS_DIR")
    ap.add_argument("--tables-root", default=os.path.join(_HERE, "tables"),
                    help="where --check finds the table set named in the manifest")
    a = ap.parse_args()

    if a.check:
        ok = check(a.check, a.tables_root)
        print("OK" if ok else "STALE")
        return 0 if ok else 1
    if not a.tables or not a.out_dir:
        ap.error("--tables and --out-dir are required")
    manifest, files = build(a.tables, a.shots, a.seed, a.over_grow, a.bps, a.state)
    write(a.out_dir, manifest, files)
    total = sum(os.path.getsize(os.path.join(a.out_dir, "grow_" + n + ".mem")) for n in files)
    print(f"{a.out_dir}: {manifest['n_shots']} shots, {manifest['n_seeds']} seeds, "
          f"{manifest['n_steps']} steps, {manifest['n_winners']} winners, "
          f"{total / 1024:.0f} KiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
