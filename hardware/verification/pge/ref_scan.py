"""ref_scan.py - what the hardware scan computes, over the compiler's tables.

One sweep = one winner; a scan = m sweeps with the winners excluded.  Oracle
for the SystemC and RTL scan blocks; equal to the golden model's selection
(test_ref_scan.py).  Reads only compiler output (CheckEntries, FaultTables,
bank split, quant) plus the hardware's per-shot state (cluster checks mask,
has_available, dp, available words).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Winner:
    vw: int
    fault: int
    check: int        # the check it was found through (pi)
    position: int     # its position in that check's row


def sweep(entries, quant, part, boundary: int, dp: list[int],
          available: list[int], excluded: dict[int, int]) -> Optional[Winner]:
    """One winner over ``boundary`` (W-bit mask of checks): each check
    contributes its first eligible entry (rows are sorted), minimum by
    (vw, fault) wins.  ``excluded[pi]`` = positions hidden this step."""
    best: Optional[Winner] = None
    mask = boundary
    while mask:
        pi = (mask & -mask).bit_length() - 1
        mask &= mask - 1
        eligible = available[pi] & ~excluded.get(pi, 0)
        if eligible == 0:
            continue
        p = (eligible & -eligible).bit_length() - 1
        b, a = part.bank_of_index(pi), entries.base[pi] + p
        fault = entries.fault_id_store[b][a]
        vw = quant.vw_add(dp[pi],
                          quant.weight_to_vw(entries.weight_store[b][a]))
        if best is None or (vw, fault) < (best.vw, best.fault):
            best = Winner(vw, fault, pi, p)
    return best


def scan(entries, fault_tables, quant, part, m: int, cluster_checks: int,
         has_available: int, dp: list[int], available: list[int]
         ) -> list[Winner]:
    """m sweeps over the latched boundary; each winner's positions in ALL
    its checks join the exclusion list before the next sweep.  Stops early
    when a sweep finds nothing."""
    boundary = cluster_checks & has_available
    excluded: dict[int, int] = {}
    winners: list[Winner] = []
    for _ in range(m):
        w = sweep(entries, quant, part, boundary, dp, available, excluded)
        if w is None:
            break
        winners.append(w)
        for pi, p in zip(fault_tables.checks_pi[w.fault],
                         fault_tables.positions[w.fault]):
            excluded[pi] = excluded.get(pi, 0) | (1 << p)
    return winners
