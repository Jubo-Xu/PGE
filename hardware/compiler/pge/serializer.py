"""serializer.py - write a compiled PGE configuration to memfiles + manifest + report.

  results/<config-name>__<circuit-key>/
    <circuit>.stim, <config>.json, manifest.json, report.txt
    mem/<memory>/<memory>[_bankNN].mem   bin|hex, LSB = bit 0; flat/ links every file by bare name
    json/fault_to_checks.json, json/circuit_data.json   validation only

Physical layout: a memory is sized to the hardware capacity (every fault word
carries max_fault_degree slots, surplus slots valid = 0).  The manifest
describes every memory, emitted or not (M_T: parameters only), with
``indexed_by``:
  check   relabelled detector index: bank = index & (B-1), offset = index >> log2(B),
          depth = max_depth; carries an ``addressing`` block
  fault   one flat word per fault; its check indices sit in distinct banks (at most P each)
  entry   per-bank flat list of a check's sorted faults, reached as base[check] + position
Every pack_* has a verify_* that decodes the words produced and re-derives the
content and the banking rule from them.
"""

from __future__ import annotations

import json
import os
import re
import shutil

from typing import Optional

from config import PGEConfig
from grow_tables import (AvailableImages, CheckEntries, FaultTables,
                         build_available_images, build_check_entries,
                         build_fault_tables, quant_config)
from parser import ParsedCircuit
from partition import BankPartition


# --------------------------------------------------------------------------- #
# flat view: every memfile by bare name, for the RTL testbenches and Vivado
# --------------------------------------------------------------------------- #
def write_flat_view(root: str) -> str:
    """Create relative symlinks ``<root>/flat/<name>.mem`` -> ``../mem/<group>/<name>.mem``
    (the RTL loads a set by bare file name from MEM_DIR).  Idempotent."""
    mem = os.path.join(root, "mem")
    flat = os.path.join(root, "flat")
    os.makedirs(flat, exist_ok=True)
    for dirpath, _, files in os.walk(mem):
        for name in files:
            link = os.path.join(flat, name)
            target = os.path.relpath(os.path.join(dirpath, name), flat)
            if os.path.islink(link) or os.path.exists(link):
                os.remove(link)
            os.symlink(target, link)
    return flat


# --------------------------------------------------------------------------- #
# small helpers (same semantics as the control-system serializer)
# --------------------------------------------------------------------------- #
def _bits(n: int) -> int:
    """Bits needed to index ``n`` values, at least 1."""
    return max(1, (max(1, n) - 1).bit_length())


def _log2_exact(n: int) -> int:
    """log2 of a power of two.  0 for n == 1."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError(f"expected a power of two, got {n}")
    return n.bit_length() - 1


def _word(v: int, width: int, fmt: str) -> str:
    return format(v, f"0{width}b") if fmt == "bin" else format(v, f"0{-(-width // 4)}x")


def _example_name(circuit_path: str, config_name: str) -> str:
    base = re.sub(r"\.stim$", "", os.path.basename(circuit_path))
    kv = dict(re.findall(r"([A-Za-z0-9_]+)=([^,]+)", base))
    tag = ",".join(f"{k}={kv[k]}" for k in ("d1", "d2", "b", "p") if k in kv)
    return f"{config_name}__{tag or base}"


# --------------------------------------------------------------------------- #
# fault_to_checks
# --------------------------------------------------------------------------- #
def pack_fault_to_checks(parsed: ParsedCircuit,
                         part: BankPartition) -> tuple[list[int], dict]:
    """One word per fault: max_fault_degree slots of {valid (bit 0), relabelled
    index above it}, slot 0 in the low bits, indices ascending in pi (a
    fault's checks are consumed as a set, so the order is free)."""
    index_bits = _bits(part.width)

    # The slot layout, declared once and used for every word below; *_bit_pos
    # are positions within a slot.
    spec = {
        "slots":         parsed.max_fault_degree,
        "slot_bits":     1 + index_bits,
        "valid_bit_pos": 0,
        "index_bit_pos": 1,
        "index_bits":    index_bits,
        "slot0_at_lsb":  True,
        "word_bits":     parsed.max_fault_degree * (1 + index_bits),
    }

    slots     = spec["slots"]
    slot_bits = spec["slot_bits"]
    valid     = 1 << spec["valid_bit_pos"]
    ishift    = spec["index_bit_pos"]

    words: list[int] = []
    for checks in parsed.fault_to_checks:
        if len(checks) > slots:
            raise AssertionError(
                f"fault degree {len(checks)} exceeds max_fault_degree {slots}"
            )
        # Surplus slots stay zero (valid = 0).
        w = 0
        for i, pi in enumerate(sorted(part.relabel[c] for c in checks)):
            w |= (valid | (pi << ishift)) << (i * slot_bits)
        words.append(w)

    return words, spec


def verify_fault_to_checks(words: list[int],
                           spec: dict,
                           parsed: ParsedCircuit,
                           part: BankPartition) -> None:
    """Decode the words through ``spec`` and check: surplus slots all zero,
    decoded index set == pi(fault_to_checks[j]), banking rule holds under
    bit-slice bank extraction."""
    slots, slot_bits = spec["slots"], spec["slot_bits"]
    slot_mask  = (1 << slot_bits) - 1
    valid_mask = 1 << spec["valid_bit_pos"]
    ishift     = spec["index_bit_pos"]
    index_mask = (1 << spec["index_bits"]) - 1

    if len(words) != parsed.n_fault:
        raise AssertionError(
            f"packed {len(words)} words for {parsed.n_fault} faults")

    for j, w in enumerate(words):
        checks = parsed.fault_to_checks[j]

        if w >> (len(checks) * slot_bits):
            raise AssertionError(
                f"fault {j}: bits set above its {len(checks)} used slots; "
                f"surplus slots must be all-zero (valid = 0)"
            )

        decoded: list[int] = []
        for i in range(slots):
            slot = (w >> (i * slot_bits)) & slot_mask
            if slot & valid_mask:
                decoded.append((slot >> ishift) & index_mask)

        expected = sorted(part.relabel[c] for c in checks)
        if decoded != expected:
            raise AssertionError(
                f"fault {j}: decoded checks {decoded} != expected {expected}"
            )

        counts: dict[int, int] = {}
        for pi in decoded:
            b = pi & (part.banks - 1)          # the RTL's bit-slice, not check_bank
            counts[b] = counts.get(b, 0) + 1
            if counts[b] > part.ports_per_bank:
                raise AssertionError(
                    f"fault {j}: {counts[b]} checks in bank {b} "
                    f"(P={part.ports_per_bank}) after packing"
                )


# --------------------------------------------------------------------------- #
# fault_id_store / weight_store (grow block, per-bank flattened)
# --------------------------------------------------------------------------- #
def pack_check_stores(entries: CheckEntries, n_fault: int
                      ) -> tuple[list[list[int]], list[list[int]], dict]:
    """fault_id_store and weight_store, one word list per bank, no padding;
    one shared descriptor (same addressing base[pi] + position, only the
    word width differs)."""
    spec = {
        "banks":         len(entries.bank_entries),
        "bank_depth":    list(entries.bank_entries),      # words in each bank's file
        "max_depth":     max(entries.bank_entries),       # sizes the hardware instance
        "address_bits":  _bits(max(entries.bank_entries)),
        "fault_id_bits": _bits(n_fault),
        "weight_bits":   entries.weight_bits,
    }
    return ([list(s) for s in entries.fault_id_store],
            [list(s) for s in entries.weight_store], spec)


def verify_check_stores(fault_ids: list[list[int]],
                        weights: list[list[int]],
                        spec: dict,
                        entries: CheckEntries,
                        part: BankPartition) -> None:
    """Re-derive every check's row from the per-bank lists through base
    alone, and check every word fits its declared width."""
    if not (len(fault_ids) == len(weights) == spec["banks"]):
        raise AssertionError("check stores: bank count mismatch")
    for b in range(spec["banks"]):
        if not (len(fault_ids[b]) == len(weights[b]) == spec["bank_depth"][b]):
            raise AssertionError(f"check stores: bank {b} depth mismatch")
        if any(not (0 <= w < (1 << spec["fault_id_bits"])) for w in fault_ids[b]):
            raise AssertionError(f"fault_id_store bank {b}: word exceeds width")
        if any(not (0 <= w < (1 << spec["weight_bits"])) for w in weights[b]):
            raise AssertionError(f"weight_store bank {b}: word exceeds width")
    for pi, row in enumerate(entries.rows):
        b, lo = part.bank_of_index(pi), entries.base[pi]
        if fault_ids[b][lo:lo + len(row)] != row:
            raise AssertionError(f"fault_id_store: row of check {pi} not "
                                 f"recoverable through base")


# --------------------------------------------------------------------------- #
# base / available / has_available (grow block, check-indexed)
# --------------------------------------------------------------------------- #
def _check_addressing(part: BankPartition) -> dict:
    """How a relabelled index splits into bank and offset; the same block for
    every check-indexed memory, M_T included."""
    return {
        "bank_bits":        _log2_exact(part.banks),
        "offset_bits":      _bits(part.max_depth),
        "index_bits":       _bits(part.width),
        "bank_is_low_bits": True,
    }


def pack_check_tables(entries: CheckEntries, images: AvailableImages,
                      part: BankPartition, address_bits: int) -> dict:
    """base, available (check-indexed, one word per pi, holes 0, with the
    addressing block) and has_available (one W-bit word, bit pi = check pi).
    ``address_bits`` = the check stores' address width = a base word."""
    addressing = _check_addressing(part)
    return {
        "base": {
            "words": list(entries.base),
            "spec": {"indexed_by": "check", "depth": part.width,
                     "word_bits": address_bits, "addressing": addressing},
        },
        "available": {
            "words": list(images.available),
            "spec": {"indexed_by": "check", "depth": part.width,
                     "word_bits": images.max_degree, "addressing": addressing},
        },
        "has_available": {
            "words": [images.has_available],
            "spec": {"indexed_by": "check", "depth": 1,
                     "word_bits": part.width, "bit_is_check_index": True},
        },
    }


def verify_check_tables(tables: dict, entries: CheckEntries,
                        stores_spec: dict, part: BankPartition) -> None:
    """Widths, base within its bank's depth, available popcount = degree,
    has_available = (degree > 0), all re-derived from the rows."""
    for name, t in tables.items():
        words, bits = t["words"], t["spec"]["word_bits"]
        if len(words) != t["spec"]["depth"]:
            raise AssertionError(f"{name}: depth mismatch")
        if any(not (0 <= w < (1 << bits)) for w in words):
            raise AssertionError(f"{name}: word exceeds {bits} bits")
    has = tables["has_available"]["words"][0]
    for pi, row in enumerate(entries.rows):
        b = part.bank_of_index(pi)
        base = tables["base"]["words"][pi]
        if row and not (base + len(row) <= stores_spec["bank_depth"][b]):
            raise AssertionError(f"base: check {pi} runs past bank {b}")
        if tables["available"]["words"][pi].bit_count() != len(row):
            raise AssertionError(f"available: check {pi} popcount != degree")
        if ((has >> pi) & 1) != (1 if row else 0):
            raise AssertionError(f"has_available: check {pi} wrong")


# --------------------------------------------------------------------------- #
# fault_positions / fault_info (grow block, fault-indexed)
# --------------------------------------------------------------------------- #
def pack_fault_tables(ft: FaultTables, f2c_spec: dict, max_degree: int) -> dict:
    """fault_positions (slot i = the fault's position in the check named by
    slot i of fault_to_checks; no valid bit) and fault_info ({L_bits low,
    ready_round above}), one word per fault."""
    pos_bits = _bits(max_degree)
    slots = f2c_spec["slots"]
    pos_spec = {
        "indexed_by":   "fault",
        "depth":        len(ft.positions),
        "slots":        slots,
        "slot_bits":    pos_bits,
        "slot0_at_lsb": True,
        "word_bits":    slots * pos_bits,
        "aligned_with": "fault_to_checks",
    }
    pos_words = [sum(p << (i * pos_bits) for i, p in enumerate(ps))
                 for ps in ft.positions]

    round_bits = _bits(ft.total_rounds)
    info_spec = {
        "indexed_by":    "fault",
        "depth":         len(ft.ready_round),
        "L_bit_pos":     0,
        "L_bits":        ft.n_obs,
        "round_bit_pos": ft.n_obs,
        "round_bits":    round_bits,
        "word_bits":     ft.n_obs + round_bits,
    }
    info_words = [L | (r << ft.n_obs)
                  for L, r in zip(ft.L_bits, ft.ready_round)]

    return {"fault_positions": {"words": pos_words, "spec": pos_spec},
            "fault_info":      {"words": info_words, "spec": info_spec}}


def verify_fault_tables(tables: dict, ft: FaultTables, entries: CheckEntries,
                        part: BankPartition) -> None:
    """Decode both words from their specs alone; every decoded position must
    put the fault at base+position of its check's row, and round / L bits
    must match the content stage."""
    pos, info = tables["fault_positions"], tables["fault_info"]
    ps, isp = pos["spec"], info["spec"]
    if len(pos["words"]) != ps["depth"] or len(info["words"]) != isp["depth"]:
        raise AssertionError("fault tables: depth mismatch")
    slot_mask = (1 << ps["slot_bits"]) - 1
    for j, (pw, iw) in enumerate(zip(pos["words"], info["words"])):
        if pw >> ps["word_bits"] or iw >> isp["word_bits"]:
            raise AssertionError(f"fault {j}: word exceeds width")
        for i, pi in enumerate(ft.checks_pi[j]):
            p = (pw >> (i * ps["slot_bits"])) & slot_mask
            b = part.bank_of_index(pi)
            if entries.fault_id_store[b][entries.base[pi] + p] != j:
                raise AssertionError(
                    f"fault_positions: fault {j} slot {i} (check {pi}) "
                    f"position {p} does not hold fault {j}")
        L = (iw >> isp["L_bit_pos"]) & ((1 << isp["L_bits"]) - 1)
        r = (iw >> isp["round_bit_pos"]) & ((1 << isp["round_bits"]) - 1)
        if L != ft.L_bits[j] or r != ft.ready_round[j]:
            raise AssertionError(f"fault_info: fault {j} decodes wrong")


# --------------------------------------------------------------------------- #
# memory descriptors
# --------------------------------------------------------------------------- #
def memory_specs(parsed: ParsedCircuit,
                 part: BankPartition,
                 f2c_spec: dict,
                 grow: Optional[dict] = None) -> dict:
    """One descriptor per memory, emitted or not: generated, indexed_by
    (fault | check | entry, see the module header), banks, depth (the
    hardware instance depth = deepest bank), word_bits, total_bits = banks *
    depth * word_bits, ``addressing`` on check-indexed memories, ``entry`` =
    the word layout.  ``grow`` = the packed grow-block tables; None emits the
    v1 memories only."""
    addressing = _check_addressing(part)

    f2c_total = parsed.n_fault * f2c_spec["word_bits"]
    t_total = part.banks * part.max_depth * part.width

    mems = {
        "fault_to_checks": {
            "generated":  True,
            "indexed_by": "fault",
            "banks":      1,
            "depth":      parsed.n_fault,
            "word_bits":  f2c_spec["word_bits"],
            "total_bits": f2c_total,
            "entry":      dict(f2c_spec),
        },
        "M_T": {
            "generated":  False,
            "indexed_by": "check",
            "banks":      part.banks,
            "depth":      part.max_depth,
            "word_bits":  part.width,
            "total_bits": t_total,
            "addressing": addressing,
        },
    }
    if grow is None:
        return mems

    st  = grow["stores_spec"]
    ct  = grow["check_tables"]
    ftb = grow["fault_tables"]

    def phys(name: str, indexed_by: str, banks: int, depth: int,
             word_bits: int, **extra) -> None:
        mems[name] = {"generated": True, "indexed_by": indexed_by,
                      "banks": banks, "depth": depth, "word_bits": word_bits,
                      "total_bits": banks * depth * word_bits, **extra}

    phys("fault_id_store", "entry", st["banks"], st["max_depth"],
         st["fault_id_bits"], entry=dict(st), files="one per bank")
    phys("weight_store", "entry", st["banks"], st["max_depth"],
         st["weight_bits"], entry=dict(st), files="one per bank")
    phys("base", "check", part.banks, part.max_depth,
         ct["base"]["spec"]["word_bits"], addressing=addressing,
         files="one per bank")
    phys("available", "check", part.banks, part.max_depth,
         ct["available"]["spec"]["word_bits"], addressing=addressing,
         files="one per bank")
    phys("has_available", "check", 1, 1, part.width, bit_is_check_index=True)
    phys("fault_positions", "fault", 1, parsed.n_fault,
         ftb["fault_positions"]["spec"]["word_bits"],
         entry=dict(ftb["fault_positions"]["spec"]))
    phys("fault_info", "fault", 1, parsed.n_fault,
         ftb["fault_info"]["spec"]["word_bits"],
         entry=dict(ftb["fault_info"]["spec"]))
    return mems


# --------------------------------------------------------------------------- #
# validation-only circuit data
# --------------------------------------------------------------------------- #
def circuit_data(parsed: ParsedCircuit) -> dict:
    """Original-space circuit structures for validation only (no .mem
    counterpart): validate.py rebuilds the reference model from them (so a
    control-system time_round survives) and asserts decode(memfile) ==
    pi(fault_to_checks)."""
    return {
        "_about": "Validation only; not consumed by hardware. "
                  "Detector indices here are ORIGINAL (pre-relabel).",
        "n_det":                 parsed.n_det,
        "n_fault":               parsed.n_fault,
        "n_obs":                 parsed.n_obs,
        "total_rounds":          parsed.total_rounds,
        "n_logical_check_nodes": parsed.n_logical_check_nodes,
        "time_round_source":     parsed.time_round_source,
        "time_round":            [int(t) for t in parsed.time_round],
        "fault_to_checks":       [[int(c) for c in cs]
                                  for cs in parsed.fault_to_checks],
        "prob":                  [float(p) for p in parsed.prob],
        "L_bits":                [int(b) for b in parsed.L_bits],
    }


# --------------------------------------------------------------------------- #
# the serializer
# --------------------------------------------------------------------------- #
class Serializer:
    """Writes one compiled configuration to disk."""

    def __init__(self, parsed: ParsedCircuit, part: BankPartition,
                 cfg: PGEConfig) -> None:
        self.parsed = parsed
        self.part = part
        self.cfg = cfg

        # Checked before anything is written.
        if parsed.n_logical_check_nodes:
            raise ValueError(
                f"circuit has {parsed.n_logical_check_nodes} logical check "
                f"nodes; the v1 engine supports none"
            )
        if cfg.banks != part.banks or cfg.ports_per_bank != part.ports_per_bank:
            raise ValueError(
                f"config declares B={cfg.banks}, P={cfg.ports_per_bank} but the "
                f"partition used B={part.banks}, P={part.ports_per_bank}"
            )

    # ------------------------------------------------------------------ #
    def write(self, out_root: str, circuit_path: str, config_path: str,
              mem_fmt: str = "bin") -> str:
        if mem_fmt not in ("bin", "hex"):
            raise ValueError(f"mem_fmt must be 'bin' or 'hex', got {mem_fmt!r}")

        parsed, part = self.parsed, self.part
        words, f2c_spec = pack_fault_to_checks(parsed, part)
        verify_fault_to_checks(words, f2c_spec, parsed, part)

        # Grow-block tables need fixed-point weights; a float config emits the
        # v1 memories only.
        grow = None
        if self.cfg.quant.quantized:
            quant   = quant_config(self.cfg.quant)
            entries = build_check_entries(parsed, part, quant)
            images  = build_available_images(entries)
            ft      = build_fault_tables(parsed, part, entries)
            ids, ws, st = pack_check_stores(entries, parsed.n_fault)
            verify_check_stores(ids, ws, st, entries, part)
            ct = pack_check_tables(entries, images, part, st["address_bits"])
            verify_check_tables(ct, entries, st, part)
            ftb = pack_fault_tables(ft, f2c_spec, entries.max_degree)
            verify_fault_tables(ftb, ft, entries, part)
            grow = {"stores_spec": st, "check_tables": ct,
                    "fault_tables": ftb, "fault_ids": ids, "weights": ws}
        mems = memory_specs(parsed, part, f2c_spec, grow)

        root = os.path.join(out_root, _example_name(circuit_path, self.cfg.name))
        os.makedirs(os.path.join(root, "mem"), exist_ok=True)
        os.makedirs(os.path.join(root, "json"), exist_ok=True)

        shutil.copyfile(circuit_path,
                        os.path.join(root, os.path.basename(circuit_path)))
        shutil.copyfile(config_path,
                        os.path.join(root, os.path.basename(config_path)))

        self._write_mem(os.path.join(root, "mem", "fault_to_checks.mem"),
                        words, f2c_spec["word_bits"], mem_fmt)
        if grow is not None:
            self._write_grow(root, grow, mem_fmt)

        with open(os.path.join(root, "json", "fault_to_checks.json"), "w") as f:
            json.dump({
                "spec": f2c_spec,
                "rows": [sorted(part.relabel[c] for c in checks)
                         for checks in parsed.fault_to_checks],
            }, f, indent=1)

        with open(os.path.join(root, "json", "circuit_data.json"), "w") as f:
            json.dump(circuit_data(parsed), f, indent=1)

        manifest = self._manifest(circuit_path, config_path, mems, mem_fmt)
        with open(os.path.join(root, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=1)

        with open(os.path.join(root, "report.txt"), "w") as f:
            f.write(self._report(circuit_path, mems))

        write_flat_view(root)
        return root

    # ------------------------------------------------------------------ #
    @staticmethod
    def _write_mem(path: str, words: list[int], width: int,
                   mem_fmt: str) -> None:
        with open(path, "w") as f:
            for w in words:
                f.write(_word(w, width, mem_fmt) + "\n")

    def _write_grow(self, root: str, grow: dict, mem_fmt: str) -> None:
        """One folder per memory, one file per bank for banked memories, file
        names carrying the memory name.  Check-indexed banked memories (base,
        available) are de-interleaved: bank b's file holds offsets 0..D-1
        (pi = offset * B + b), holes as 0."""
        part = self.part
        st, ct, ftb = grow["stores_spec"], grow["check_tables"], grow["fault_tables"]
        mem = os.path.join(root, "mem")

        def banked(name: str, per_bank: list[list[int]], width: int) -> None:
            d = os.path.join(mem, name)
            os.makedirs(d, exist_ok=True)
            for b, ws in enumerate(per_bank):
                self._write_mem(os.path.join(d, f"{name}_bank{b:02d}.mem"),
                                ws, width, mem_fmt)

        def flat(name: str, words: list[int], width: int) -> None:
            d = os.path.join(mem, name)
            os.makedirs(d, exist_ok=True)
            self._write_mem(os.path.join(d, f"{name}.mem"), words, width, mem_fmt)

        def de_interleave(words_pi: list[int]) -> list[list[int]]:
            return [[words_pi[o * part.banks + b] for o in range(part.max_depth)]
                    for b in range(part.banks)]

        banked("fault_id_store", grow["fault_ids"], st["fault_id_bits"])
        banked("weight_store",   grow["weights"],   st["weight_bits"])
        banked("base",      de_interleave(ct["base"]["words"]),
               ct["base"]["spec"]["word_bits"])
        banked("available", de_interleave(ct["available"]["words"]),
               ct["available"]["spec"]["word_bits"])
        flat("has_available",   ct["has_available"]["words"],
             ct["has_available"]["spec"]["word_bits"])
        flat("fault_positions", ftb["fault_positions"]["words"],
             ftb["fault_positions"]["spec"]["word_bits"])
        flat("fault_info",      ftb["fault_info"]["words"],
             ftb["fault_info"]["spec"]["word_bits"])

    # ------------------------------------------------------------------ #
    def _manifest(self, circuit_path: str, config_path: str,
                  mems: dict, mem_fmt: str) -> dict:
        parsed, part = self.parsed, self.part
        return {
            "circuit":    os.path.basename(circuit_path),
            "config":     os.path.basename(config_path),
            "mem_format": mem_fmt,
            "layout":     "physical",
            "grow_tables": self.cfg.quant.quantized,

            "circuit_stats": parsed.stats(),
            "partition":     part.stats(),

            # Cluster slots are a sizing number, not a memory.
            "engine": {
                "max_bits_per_step": self.cfg.max_bits_per_step,
                "max_clusters":      self.cfg.resolve_max_clusters(parsed.n_det),
                "quant":             self.cfg.quant.to_json(),
            },

            "memories":         mems,
            "total_bits":       sum(m["total_bits"] for m in mems.values()),
            "total_bits_generated": sum(m["total_bits"] for m in mems.values()
                                        if m["generated"]),

            # pi(c) for every stim detector (the inverse is derivable).
            "relabel": list(part.relabel),
        }

    # ------------------------------------------------------------------ #
    def _report(self, circuit_path: str, mems: dict) -> str:
        parsed, part = self.parsed, self.part
        kib = lambda bits: bits / 8192.0
        L: list[str] = []
        a = L.append

        a("PGE compiler report")
        a("===================")
        a(f"circuit : {os.path.basename(circuit_path)}")
        a(f"config  : {self.cfg.name} (v{self.cfg.version})")
        a("")
        a("Circuit")
        a("-------")
        a(f"  detectors           {parsed.n_det:8d}")
        a(f"  faults              {parsed.n_fault:8d}")
        a(f"  observables         {parsed.n_obs:8d}")
        a(f"  rounds              {parsed.total_rounds:8d}")
        a(f"  max fault degree    {parsed.max_fault_degree:8d}")
        a(f"  max check degree    {parsed.max_check_degree:8d}")
        a(f"  time_round source   {parsed.time_round_source:>8s}")
        if parsed.time_round_check is not None:
            chk = parsed.time_round_check
            a(f"  vs dem-coords       {'pure relabelling' if chk['pure_relabelling'] else 'DIVERGENT'}"
              f"  (one_to_one={chk['one_to_one']}, monotone={chk['monotone']},"
              f" shifted={chk['n_shifted']})")
        a("")
        title = f"Partition (B={part.banks}, P={part.ports_per_bank})"
        a(title)
        a("-" * len(title))
        a(f"  status              {part.status:>8s}   ({part.solve_time:.2f} s)")
        if not part.reproducible:
            a("  WARNING: time-limited solve — this relabelling is NOT")
            a("           reproducible; raise cpsat.time_limit_s.")
        a(f"  max_depth           {part.max_depth:8d}   lower bound {part.lower_bound}")
        a(f"  width               {part.width:8d}   = {part.banks} x {part.max_depth}")
        holes = part.width - parsed.n_det
        a(f"  holes               {holes:8d}   ({100.0 * holes / part.width:.1f}%)")
        a(f"  bank depths         {min(part.bank_depths):4d}..{max(part.bank_depths):<4d}")
        a(f"  index bits          {_bits(part.width):8d}   = bank "
          f"{_log2_exact(part.banks)} | offset {_bits(part.max_depth)}")
        a("")
        a("Memories")
        a("--------")
        a(f"  {'name':<18s}{'idx':<7s}{'banks':>6s}{'depth':>8s}"
          f"{'word':>7s}{'size':>12s}")
        for name, m in mems.items():
            a(f"  {name:<18s}{m['indexed_by']:<7s}{m['banks']:>6d}"
              f"{m['depth']:>8d}{m['word_bits']:>6d}b"
              f"{kib(m['total_bits']):>10.1f} KiB"
              f"{'' if m['generated'] else '   (params only)'}")
        a(f"  {'':<18s}{'':<7s}{'':>6s}{'':>8s}{'':>7s}{'-' * 11:>12s}")
        a(f"  {'total':<18s}{'':<7s}{'':>6s}{'':>8s}{'':>7s}"
          f"{kib(sum(m['total_bits'] for m in mems.values())):>10.1f} KiB")
        a("")
        return "\n".join(L)
