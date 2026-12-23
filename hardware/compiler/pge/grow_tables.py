"""grow_tables.py - the grow block's per-check and per-fault tables (content only).

Everything is in relabelled (pi) index space, banked by the partition; a
check's faults are sorted by the golden model's key (vw(weight), fault)
(ClusteringJITHardware._rebuild_sorted_adjacency).  Packing into words and
memfiles is serializer.py's job.

  fault_id_store[b]  bank b's checks' faults, each check's row contiguous, checks in offset order
  weight_store[b]    the matching weight words, same addressing
  base[pi]           bank-local start address of check pi's row in both stores
  available[pi]      per-shot reset word: bit p set iff position p of pi is a real entry
  has_available      W-bit per-shot reset word: bit pi set iff pi has entries
A fault's position in a check = its index in the check's row = its bit in the
available word = its offset from base[pi].
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

from config import QuantSpec
from parser import ParsedCircuit
from partition import BankPartition

# The number system lives beside the golden model, not the compiler.
_PGE_JIT = Path(__file__).resolve().parents[3] / "algorithms" / "pge_jit"
if str(_PGE_JIT) not in sys.path:
    sys.path.insert(0, str(_PGE_JIT))

from quantization_hardware import QuantConfig  # noqa: E402


def quant_config(spec: QuantSpec) -> QuantConfig:
    """The golden model's number system for this config; fixed point only."""
    if not spec.quantized:
        raise ValueError("grow tables need a fixed-point quant config "
                         "(quant.frac_bits is null)")
    return QuantConfig.fixed(spec.frac_bits, spec.weight_bits,
                             gap_bits=spec.gap_bits, vw_bits=spec.vw_bits)


@dataclass
class CheckEntries:
    """Every check's faults in physical (sorted) order, plus the two
    flattened per-bank stores and the base table that index them."""
    rows: list[list[int]]            # rows[pi] = fault ids sorted by (vw, fault); holes are []
    base: list[int]                  # base[pi] = bank-local start address of pi's entries
    fault_id_store: list[list[int]]  # fault_id_store[b] = concatenated rows of bank b, offset order
    weight_store: list[list[int]]    # weight_store[b]   = the matching weight words
    bank_entries: list[int]          # depth of each bank's two stores
    max_degree: int                  # width of an available-bits word
    weight_bits: int


def build_check_entries(parsed: ParsedCircuit, part: BankPartition,
                        quant: QuantConfig) -> CheckEntries:
    # One weight word and sort key per fault, shared by every check holding it.
    weight_word = [quant.quantize_weight(w) for w in parsed.prior_weight]
    key = [(quant.weight_to_vw(w), j) for j, w in enumerate(weight_word)]

    rows: list[list[int]] = [[] for _ in range(part.width)]
    for c, faults in enumerate(parsed.check_to_faults):
        rows[part.relabel[c]] = sorted(faults, key=lambda j: key[j])

    # Each bank's store in offset order, no gaps; a hole has no entries.
    base =[0] * part.width
    fault_id_store: list[list[int]] = [[] for _ in range(part.banks)]
    weight_store: list[list[int]] = [[] for _ in range(part.banks)]
    for pi in range(part.width):
        b = part.bank_of_index(pi)
        base[pi] = len(fault_id_store[b])
        fault_id_store[b].extend(rows[pi])
        weight_store[b].extend(weight_word[j] for j in rows[pi])

    return CheckEntries(rows=rows, base=base,
                        fault_id_store=fault_id_store,
                        weight_store=weight_store,
                        bank_entries=[len(s) for s in fault_id_store],
                        max_degree=parsed.max_check_degree,
                        weight_bits=quant.weight_bits)


@dataclass
class AvailableImages:
    """Per-shot reset values of the two availability structures."""
    available: list[int]      # available[pi]: bit p set iff position p of pi is a real entry
    has_available: int        # W-bit word: bit pi set iff pi has at least one entry
    max_degree: int           # width of each available word


def build_available_images(entries: CheckEntries) -> AvailableImages:
    # A check of degree n has its low n bits set; a hole has none.
    available = [(1 << len(row)) - 1 for row in entries.rows]
    has_available = 0
    for pi, row in enumerate(entries.rows):
        if row:
            has_available |= 1 << pi
    return AvailableImages(available=available, has_available=has_available,
                           max_degree=entries.max_degree)


@dataclass
class FaultTables:
    """Per-fault tables, in fault order; slot i of ``positions`` refers to
    slot i of fault_to_checks (both sorted by relabelled index)."""
    checks_pi: list[list[int]]    # checks_pi[j] = fault j's checks, relabelled, ascending
    positions: list[list[int]]    # positions[j][i] = position of fault j in checks_pi[j][i]'s row
    ready_round: list[int]        # max time_round over the fault's checks (0 for a fault with none)
    L_bits: list[int]             # bit l set iff the fault flips observable l
    n_obs: int
    total_rounds: int


def build_fault_tables(parsed: ParsedCircuit, part: BankPartition,
                       entries: CheckEntries) -> FaultTables:
    # Position of each fault in each row, read off the rows themselves.
    pos_in: list[dict[int, int]] = [
        {j: p for p, j in enumerate(row)} for row in entries.rows
    ]

    checks_pi: list[list[int]] = []
    positions: list[list[int]] = []
    ready_round: list[int] = []
    for j, checks in enumerate(parsed.fault_to_checks):
        pis = sorted(part.relabel[c] for c in checks)
        checks_pi.append(pis)
        positions.append([pos_in[pi][j] for pi in pis])
        # Same rule as ClusteringJITHardware._compute_ready_round.
        ready_round.append(max((parsed.time_round[c] for c in checks),
                               default=0))

    return FaultTables(checks_pi=checks_pi, positions=positions,
                       ready_round=ready_round, L_bits=list(parsed.L_bits),
                       n_obs=parsed.n_obs, total_rounds=parsed.total_rounds)
