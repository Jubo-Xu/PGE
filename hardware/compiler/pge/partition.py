"""partition.py - assign check nodes to memory banks, then relabel them.

Partition: split the checks (detectors) over B banks so that every fault has
at most P checks per bank (all of a fault's checks readable in one cycle);
CP-SAT with the balance objective (minimise the deepest bank: width =
B * max_depth and the T memory grows as width ** 2).  Relabel:
pi(c) = offset(c) * B + bank(c), so bank and offset are bit-slices of the
index (B a power of two, enforced by PGEConfig); the index space has
B * max_depth slots, shallower banks leave inert holes.  The solver is not
trusted: the banking rule is re-derived and the relabelling checked to be a
bijection whose bit fields agree with the partition.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class BankPartition:
    """A validated bank assignment plus the relabelling it induces."""

    banks: int                      # B
    ports_per_bank: int             # P
    max_depth: int                  # deepest bank; the offset field's range
    width: int                      # B * max_depth, the index space size

    check_bank: list[int]           # check_bank[c]      = bank holding check c
    check_offset: list[int]         # check_offset[c]    = its row within that bank
    checks_in_bank: list[list[int]] # checks_in_bank[b]  = checks stored in bank b
    bank_depths: list[int]

    relabel: list[int]              # relabel[c]   = pi(c), the new index
    unrelabel: dict[int, int]       # unrelabel[pi(c)] = c   (holes absent)

    lower_bound: int                # ceil(max_fault_degree / P)
    status: str                     # CP-SAT status name
    solve_time: float
    objective: Optional[int]        # minimised max_depth

    @property
    def reproducible(self) -> bool:
        """True iff the solve ran to completion (OPTIMAL): the search is
        deterministic, so the result is identical across runs and machines; a
        time-limited FEASIBLE result is not."""
        return self.status == "OPTIMAL"

    def stats(self) -> dict:
        n_slots = self.width
        n_used = len(self.unrelabel)
        return {
            "banks":        self.banks,
            "ports_per_bank": self.ports_per_bank,
            "max_depth":    self.max_depth,
            "min_depth":    min(self.bank_depths) if self.bank_depths else 0,
            "width":        self.width,
            "n_checks":     n_used,
            "n_holes":      n_slots - n_used,
            "padding_frac": (n_slots - n_used) / n_slots if n_slots else 0.0,
            "bank_depths":  list(self.bank_depths),
            "lower_bound":  self.lower_bound,
            "status":       self.status,
            "reproducible": self.reproducible,
            "solve_time":   self.solve_time,
            "objective":    self.objective,
        }

    # ----------------------------------------------------------------- #
    def bank_of_index(self, pi: int) -> int:
        """Bank encoded in a relabelled index (the bit-slice the RTL uses)."""
        return pi & (self.banks - 1)

    def offset_of_index(self, pi: int) -> int:
        """Offset encoded in a relabelled index."""
        return pi // self.banks


# --------------------------------------------------------------------------- #
# validation (never trust the solver)
# --------------------------------------------------------------------------- #
def check_banking_rule(fault_to_checks: list[list[int]],
                       check_bank: list[int],
                       ports_per_bank: int) -> None:
    """Fail if any fault has more than P checks in one bank."""
    for j, checks in enumerate(fault_to_checks):
        if len(checks) <= ports_per_bank:
            continue
        counts: dict[int, int] = {}
        for c in checks:
            b = check_bank[c]
            counts[b] = counts.get(b, 0) + 1
            if counts[b] > ports_per_bank:
                raise AssertionError(
                    f"banking rule violated: fault {j} has {counts[b]} checks "
                    f"in bank {b} (P={ports_per_bank}); its checks are {checks}"
                )


def check_relabelling(part: BankPartition, n_check: int) -> None:
    """Assert distinct checks get distinct indices and that the bank / offset
    bit-sliced from an index equal the partition's assignment."""
    seen: dict[int, int] = {}
    for c in range(n_check):
        pi = part.relabel[c]
        if not (0 <= pi < part.width):
            raise AssertionError(
                f"relabelled index {pi} for check {c} is outside the index "
                f"space [0, {part.width})"
            )
        if pi in seen:
            raise AssertionError(
                f"relabelling is not injective: checks {seen[pi]} and {c} "
                f"both map to index {pi}"
            )
        seen[pi] = c

        if part.bank_of_index(pi) != part.check_bank[c]:
            raise AssertionError(
                f"bit-slice bank {part.bank_of_index(pi)} != assigned bank "
                f"{part.check_bank[c]} for check {c} (index {pi})"
            )
        if part.offset_of_index(pi) != part.check_offset[c]:
            raise AssertionError(
                f"bit-slice offset {part.offset_of_index(pi)} != assigned "
                f"offset {part.check_offset[c]} for check {c} (index {pi})"
            )


# --------------------------------------------------------------------------- #
# the solver
# --------------------------------------------------------------------------- #
def partition(fault_to_checks: list[list[int]],
              n_check: int,
              banks: int,
              ports_per_bank: int = 1,
              time_limit_s: float = 60.0,
              num_workers: int = 8) -> BankPartition:
    """Assign checks to ``banks`` banks with CP-SAT, then relabel.

    ValueError: banks not a power of two, below ceil(max_fault_degree / P), or
    no assignment found within the time limit.  AssertionError: the returned
    assignment or the relabelling fails validation.
    """
    if banks < 1 or (banks & (banks - 1)) != 0:
        raise ValueError(f"banks must be a power of two, got {banks}")
    if ports_per_bank < 1:
        raise ValueError(f"ports_per_bank must be >= 1, got {ports_per_bank}")

    max_fault_degree = max((len(c) for c in fault_to_checks), default=0)
    lower_bound = (-(-max_fault_degree // ports_per_bank)
                   if max_fault_degree else 0)
    if banks < lower_bound:
        raise ValueError(
            f"banks={banks} is below the feasible floor "
            f"ceil(max_fault_degree/P) = ceil({max_fault_degree}/"
            f"{ports_per_bank}) = {lower_bound}; a single fault touching "
            f"{max_fault_degree} checks cannot be spread over fewer banks"
        )

    try:
        from ortools.sat.python import cp_model
    except ImportError as e:                      # pragma: no cover
        raise ValueError(
            "OR-Tools is required for the bank partition; "
            "`pip install ortools`"
        ) from e

    t0 = time.perf_counter()
    model = cp_model.CpModel()

    # x[c][b] = check c is stored in bank b (booleans: capacity and depth are
    # linear sums for any P).
    x =[[model.new_bool_var(f"x_{c}_{b}") for b in range(banks)]
         for c in range(n_check)]

    for c in range(n_check):
        model.add_exactly_one(x[c])

    # The banking rule; faults of degree <= P impose nothing.
    for checks in fault_to_checks:
        if len(checks) <= ports_per_bank:
            continue
        for b in range(banks):
            model.add(sum(x[c][b] for c in checks) <= ports_per_bank)

    # Balance: minimise the deepest bank.
    depth =[model.new_int_var(0, n_check, f"depth_{b}") for b in range(banks)]
    for b in range(banks):
        model.add(depth[b] == sum(x[c][b] for c in range(n_check)))
    max_depth_var = model.new_int_var(0, n_check, "max_depth")
    model.add_max_equality(max_depth_var, depth)
    model.minimize(max_depth_var)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)

    # Reproducibility: the default parallel portfolio returns a different
    # optimal assignment on every run; interleave_search makes the
    # multi-worker search deterministic.
    solver.parameters.interleave_search = True
    solver.parameters.random_seed = 0

    status = solver.solve(model)
    solve_time = time.perf_counter() - t0

    # OPTIMAL = proved best; FEASIBLE = valid but time-limited.  Both usable.
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError(
            f"CP-SAT found no bank assignment for banks={banks}, "
            f"P={ports_per_bank} (status {solver.status_name(status)}); "
            f"raise banks or cpsat.time_limit_s"
        )

    check_bank = [
        next(b for b in range(banks) if solver.value(x[c][b]))
        for c in range(n_check)
    ]

    check_banking_rule(fault_to_checks, check_bank, ports_per_bank)

    # Per-bank contents ascending by check index, so offsets are reproducible.
    checks_in_bank: list[list[int]] = [[] for _ in range(banks)]
    for c in range(n_check):
        checks_in_bank[check_bank[c]].append(c)

    check_offset = [0] * n_check
    for b, contents in enumerate(checks_in_bank):
        for offset, c in enumerate(contents):
            check_offset[c] = offset

    bank_depths = [len(v) for v in checks_in_bank]
    max_depth = max(bank_depths) if bank_depths else 0
    width = banks * max_depth

    relabel = [check_offset[c] * banks + check_bank[c] for c in range(n_check)]
    unrelabel = {relabel[c]: c for c in range(n_check)}

    part = BankPartition(
        banks=banks,
        ports_per_bank=ports_per_bank,
        max_depth=max_depth,
        width=width,
        check_bank=check_bank,
        check_offset=check_offset,
        checks_in_bank=checks_in_bank,
        bank_depths=bank_depths,
        relabel=relabel,
        unrelabel=unrelabel,
        lower_bound=lower_bound,
        status=solver.status_name(status),
        solve_time=solve_time,
        objective=(int(solver.objective_value)
                   if solver.objective_value is not None else None),
    )

    check_relabelling(part, n_check)
    return part
