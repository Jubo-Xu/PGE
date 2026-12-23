#!/usr/bin/env python3
"""gen_shot_stream.py - a shot stream for the PGE batch runs (pge_batch, tb_PGE_batch).

A shot stream = what the PGE top receives over a batch of shots: per shot,
total_rounds words of WIDTH bits, word r = the syndrome bits of round r in pi
space.  It is the round_word part of a grow vector set (hex, no recorded ops).

Shot sources:
  --dets FILE.b8      stim b8 detection events (the experiments' sample layout); --shots = first N
  --shots N --seed S  sample the table set's own DEM
--expected also runs the golden model (set's quantisation, run_sync pacing) and
records reject (N_L > 0 at the end of the shot) and, for a reject, the round
whose processing first flags it + 1 (the top's consumed_round at the reject).

Output directory:
  stream_round_word.mem          n_shots * total_rounds lines, WIDTH bits, hex
  stream_expected_reject.mem     n_shots lines, 1 bit            (--expected)
  stream_expected_round.mem      n_shots lines, round_bits + 1   (--expected)
  manifest.json                  geometry from the table set, counts, the source (file + sha256, or seed)

Usage (basic_quantum env):
    gen_shot_stream.py --tables <table set dir> --out-dir DIR
                       (--dets FILE.b8 [--shots N] | --shots N [--seed S])
                       [--expected --over-grow K [--bps m]]
"""
from __future__ import annotations

import argparse
import hashlib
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

FILES = ("round_word", "expected_reject", "expected_round")


def hexword(value: int, width: int) -> str:
    if value < 0 or value >> width:
        raise ValueError(f"value {value} does not fit {width} bits")
    return format(value, f"0{(width + 3) // 4}x")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TableSet:
    """What the stream needs from a compiled table set."""

    def __init__(self, tables_dir: str):
        self.dir = tables_dir
        with open(os.path.join(tables_dir, "manifest.json")) as fh:
            self.man = json.load(fh)
        with open(os.path.join(tables_dir, self.man["config"])) as fh:
            self.cfg = json.load(fh)
        self.circuit = os.path.join(tables_dir, self.man["circuit"])
        self.width = int(self.man["partition"]["width"])
        self.banks = int(self.man["partition"]["banks"])
        self.relabel = [int(x) for x in self.man["relabel"]]
        self.n_det = len(self.relabel)
        self.m = int(self.man["engine"]["max_bits_per_step"])
        self.round_bits = int(self.man["memories"]["fault_info"]["entry"]["round_bits"])
        self.parsed = parse(self.circuit)
        self.pcm = build_relabelled_pcm(self.parsed, self.relabel, self.width)
        self.total_rounds = int(self.pcm.total_rounds)
        # bit pi of round word r is set iff the detector at pi fired and lives in round r
        self.round_masks = [np.asarray(self.pcm.time_round == r, dtype=bool)
                            for r in range(self.total_rounds)]

    def dem(self) -> stim.DetectorErrorModel:
        if self.circuit.endswith(".stim"):
            return stim.Circuit.from_file(self.circuit).detector_error_model(decompose_errors=False)
        return stim.DetectorErrorModel.from_file(self.circuit)

    def model(self) -> ClusteringJITGlobalHardware:
        """The golden model of this set: its quantisation and its cluster
        slot count C (a shot needing more ends as stuck = reject)."""
        return ClusteringJITGlobalHardware(
            self.pcm, quant=quant_config(QuantSpec(**self.cfg["quant"])),
            max_clusters=int(self.man["engine"]["max_clusters"]))


def load_dets(path: str, n_det: int, shots: int | None) -> np.ndarray:
    dets = stim.read_shot_data_file(path=path, format="b8", num_detectors=n_det)
    dets = np.asarray(dets, dtype=np.uint8)
    if shots is not None:
        if shots > len(dets):
            raise ValueError(f"{path} holds {len(dets)} shots, --shots {shots}")
        dets = dets[:shots]
    return dets


def round_words(ts: TableSet, dets: np.ndarray) -> list[str]:
    """n_shots * total_rounds hex lines, shot-major."""
    s_pi = permute_syndrome(dets, ts.relabel, ts.width).astype(bool)
    weights = 1 << np.arange(ts.width, dtype=object)
    lines = []
    for row in s_pi:
        for mask in ts.round_masks:
            sel = row & mask
            word = int(np.sum(weights[sel])) if sel.any() else 0
            lines.append(hexword(word, ts.width))
    return lines


def expected(ts: TableSet, dets: np.ndarray, over_grow: int, m: int) -> tuple[list[str], list[str], dict]:
    """The model's reject flag and reject round (+1) per shot as mem lines,
    plus a summary (rejects, stuck = slots exhausted, slot usage max and
    1-1e-4 quantile)."""
    model = ts.model()
    s_pi = permute_syndrome(dets, ts.relabel, ts.width)
    rej, rnd, slots, n_stuck = [], [], [], 0
    for row in s_pi:
        st = run_sync(model, row, over_grow_step=over_grow, bits_per_step=m,
                      gap_type="binary", collect_stats=True)
        traj = st["gap_trajectory"]
        first = next((r for r, g in enumerate(traj) if g < 0), None)
        rej.append(hexword(int(first is not None), 1))
        rnd.append(hexword(0 if first is None else first + 1, ts.round_bits + 1))
        slots.append(int(st["n_cluster_slots_used"]))
        n_stuck += int(st["slots_exhausted"])
    summary = {"n_rejected": sum(int(x, 16) for x in rej), "n_stuck": n_stuck,
               "max_clusters": model.max_clusters,
               "slots_max": max(slots), "slots_q9999": int(np.quantile(slots, 1 - 1e-4))}
    return rej, rnd, summary


def build(ts: TableSet, dets: np.ndarray, source: dict,
          over_grow: int | None, bps: int | None) -> tuple[dict, dict[str, list[str]]]:
    if dets.shape[1] != ts.n_det:
        raise ValueError(f"dets have {dets.shape[1]} detectors, the table set {ts.n_det}")
    files = {"round_word": round_words(ts, dets)}
    exp = None
    if over_grow is not None:
        m = int(bps) if bps else ts.m
        files["expected_reject"], files["expected_round"], summary = expected(ts, dets, over_grow, m)
        exp = {"over_grow": over_grow, "m": m, **summary}
    manifest = {
        "tables":       os.path.basename(os.path.normpath(ts.dir)),
        "mem_format":   "hex",
        "width":        ts.width,
        "banks":        ts.banks,
        "n_det":        ts.n_det,
        "total_rounds": ts.total_rounds,
        "round_bits":   ts.round_bits,
        "n_shots":      int(len(dets)),
        "source":       source,
        "expected":     exp,
        "file_line_counts": {name: len(lines) for name, lines in sorted(files.items())},
    }
    return manifest, files


def write(out_dir: str, manifest: dict, files: dict[str, list[str]]) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for name, lines in files.items():
        with open(os.path.join(out_dir, "stream_" + name + ".mem"), "w") as fh:
            fh.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
        fh.write("\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tables", required=True, help="table set directory (manifest.json, circuit, config)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--dets", help="stim b8 detection events; default: sample the set's DEM")
    ap.add_argument("--shots", type=int, help="shots to sample, or the first N of --dets")
    ap.add_argument("--seed", type=int, default=7, help="sampler seed (no --dets)")
    ap.add_argument("--expected", action="store_true", help="also record the golden model's verdicts")
    ap.add_argument("--over-grow", type=int, help="model over-grow step (--expected)")
    ap.add_argument("--bps", type=int, help="model bits per step (default: the set's m)")
    a = ap.parse_args()
    if a.expected and a.over_grow is None:
        ap.error("--expected needs --over-grow")
    if not a.dets and a.shots is None:
        ap.error("give --dets FILE.b8 or --shots N")

    ts = TableSet(a.tables)
    if a.dets:
        dets = load_dets(a.dets, ts.n_det, a.shots)
        source = {"dets": os.path.abspath(a.dets), "sha256": sha256(a.dets), "shots": int(len(dets))}
    else:
        dets = ts.dem().compile_sampler(seed=a.seed).sample(shots=a.shots, bit_packed=False)[0]
        dets = np.asarray(dets, dtype=np.uint8)
        source = {"seed": a.seed, "shots": a.shots}
    manifest, files = build(ts, dets, source, a.over_grow if a.expected else None, a.bps)
    write(a.out_dir, manifest, files)
    size = sum(os.path.getsize(os.path.join(a.out_dir, "stream_" + n + ".mem")) for n in files)
    exp = manifest["expected"]
    print(f"{a.out_dir}: {manifest['n_shots']} shots x {ts.total_rounds} rounds, W {ts.width}, "
          f"{size / 1024:.0f} KiB" + (f", model rejects {exp['n_rejected']} ({exp['n_stuck']} stuck), "
                                      f"slots max {exp['slots_max']} q9999 {exp['slots_q9999']} of C {exp['max_clusters']}"
                                      if exp else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
