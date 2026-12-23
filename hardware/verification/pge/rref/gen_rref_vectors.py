#!/usr/bin/env python3
"""gen_rref_vectors.py - test vectors for the PGE RREF hardware datapath.

Drives ``IncrementalRREFGlobal`` (algorithms/pge_jit/rref_global_hardware.py)
with synthesised transactions and records each one's hardware inputs plus the
model's complete resulting state; the emulator's test_rref_engine.cpp and the
RTL's tb_RREFEngine.sv replay the same directory.  No compiler and no
clustering are involved: the faults are synthesised to satisfy the banking
rule.  Two rules the hardware contract requires of the generator: the cluster
id set is closed over the clusters a transaction's checks touch
(close_cluster_ids_over_touched_clusters) and the logical-effect bits are
transposed to one word per fault (logical_effect_per_fault).

Output: one directory per set, binary rref_<name>.mem files, one value per
line, MSB first ($readmemb).

Usage:
    gen_rref_vectors.py --set small_w64 [--out-dir DIR]
    gen_rref_vectors.py --check <vectors_dir>      # fail if stale vs the model
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass, replace

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(_REPO_ROOT, "algorithms", "pge_jit"))

from rref_global_hardware import IncrementalRREFGlobal   # type: ignore  # noqa: E402


# ---------------------------------------------------------------------------
# geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Geometry:
    """One vector set's shape.  detector_index_space = banks * depth."""
    banks:                  int
    depth:                  int
    faults_per_transaction: int   # m, bits_per_step in the design docs
    n_cluster_slots:        int   # C
    n_observables:          int   # L
    n_random_transactions:  int   # after the scripted ones
    transactions_per_shot:  int   # short shots keep several small clusters live
    n_regions:              int   # bands of offsets, one per slot; must divide depth
    seed:                   int

    # Short shots: a long run collapses into one cluster and foreign columns
    # disappear from the test.  Region-local faults (a band of offsets per
    # slot, every bank available inside a band) keep more than one cluster
    # live per transaction and stay banking-legal.

    @property
    def detector_index_space(self) -> int:
        """Width of every bit vector: the size of the relabelled pi space."""
        return self.banks * self.depth


# tiny_w16   small enough to print an entire state by eye when something fails
# small_w64  the set ctest runs
# full_w640  the real geometry; generated on demand, not committed
VECTOR_SETS = {
    "tiny_w16":  Geometry(banks=4,  depth=4,  faults_per_transaction=4,
                          n_cluster_slots=8,  n_observables=1,
                          n_random_transactions=50,  transactions_per_shot=10,
                          n_regions=2, seed=20260818),
    "small_w64": Geometry(banks=8,  depth=8,  faults_per_transaction=4,
                          n_cluster_slots=8,  n_observables=2,
                          n_random_transactions=200, transactions_per_shot=20,
                          n_regions=4, seed=20260819),
    "full_w640": Geometry(banks=16, depth=40, faults_per_transaction=4,
                          n_cluster_slots=64, n_observables=1,
                          n_random_transactions=50,  transactions_per_shot=25,
                          n_regions=8, seed=20260820),
}


# ---------------------------------------------------------------------------
# bit formatting and the pi-space address split
# ---------------------------------------------------------------------------
def format_binary_mem_line(value: int, width: int) -> str:
    """One .mem line: binary, MSB leftmost (the serializer's convention)."""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value:#x} does not fit in {width} bits")
    return format(value, f"0{width}b")


def bank_of_detector(detector_index: int, banks: int) -> int:
    """pi(c) = offset*banks + bank, so the bank is the low bits."""
    return detector_index % banks


def offset_of_detector(detector_index: int, banks: int) -> int:
    return detector_index // banks


def detector_index(bank: int, offset: int, banks: int) -> int:
    """The inverse: where (bank, offset) lands in the pi index space."""
    return offset * banks + bank


# ---------------------------------------------------------------------------
# fault construction
# ---------------------------------------------------------------------------
def offsets_of_region(geometry: Geometry, region: int) -> list[int]:
    """The band of offsets a region owns (regions partition the offset axis,
    so every bank stays available inside a band)."""
    offsets_per_region = geometry.depth // geometry.n_regions
    first = region * offsets_per_region
    return list(range(first, first + offsets_per_region))


def region_of_cluster_slot(geometry: Geometry, cluster_slot: int) -> int:
    """Which band a slot grows in. Slots sharing a band will merge naturally."""
    return cluster_slot % geometry.n_regions


def random_banking_legal_fault(rng: random.Random, geometry: Geometry,
                               allowed_offsets: list[int]) -> int:
    """A fault's check set as a bit mask with at most one check per bank (the
    banking rule, P = 1); the check count is biased to 2 like a DEM fault."""
    largest_check_count = min(4, geometry.banks)
    likelihood_by_check_count = [0.15, 0.55, 0.20, 0.10][:largest_check_count]
    check_count = rng.choices(range(1, largest_check_count + 1),
                              weights=likelihood_by_check_count)[0]

    banks_used = rng.sample(range(geometry.banks), check_count)
    check_mask = 0
    for bank in banks_used:
        offset = rng.choice(allowed_offsets)
        check_mask |= 1 << detector_index(bank, offset, geometry.banks)
    return check_mask


def fault_from_cells(geometry: Geometry,
                     bank_offset_cells: list[tuple[int, int]]) -> int:
    """A fault from explicit (bank, offset) cells, for the scripted cases."""
    banks_used = [bank for bank, _ in bank_offset_cells]
    if len(banks_used) != len(set(banks_used)):
        raise ValueError("a fault may hold at most one check per bank")

    check_mask = 0
    for bank, offset in bank_offset_cells:
        check_mask |= 1 << detector_index(bank, offset, geometry.banks)
    return check_mask


# ---------------------------------------------------------------------------
# transactions
# ---------------------------------------------------------------------------
@dataclass
class Transaction:
    """One add_columns(c_ids, columns, s_new, L_new) call, fields in that
    order."""
    cluster_ids:                   list[int]
    fault_check_masks:             list[int]   # one bit mask per fault
    syndrome_bits:                 int
    logical_effect_per_observable: list[int]   # bit j = fault j flips it


def union_of_checks(fault_check_masks: list[int]) -> int:
    touched = 0
    for check_mask in fault_check_masks:
        touched |= check_mask
    return touched


def close_cluster_ids_over_touched_clusters(
        deliberate_cluster_ids: list[int],
        fault_check_masks: list[int],
        detector_mask_per_cluster: list[int],
        n_cluster_slots: int) -> list[int]:
    """The deliberate participants plus every cluster these checks already
    hit.  Required: stage 1 splits new-vs-old checks against an accumulating
    cluster mask, the model from the whole id set up front; they agree only
    when a fault touching a check of cluster X names X (the real clustering
    guarantees that, a random draw does not)."""
    touched = union_of_checks(fault_check_masks)

    closed_ids = set(deliberate_cluster_ids)
    for cluster in range(n_cluster_slots):
        if detector_mask_per_cluster[cluster] & touched:
            closed_ids.add(cluster)
    return sorted(closed_ids)


@dataclass
class ScriptedCase:
    """A hand-built transaction with a label; cluster ids are the deliberate
    participants only, the driver closes the set."""
    label:                         str
    deliberate_cluster_ids:        list[int]
    fault_check_masks:             list[int]
    syndrome_bits:                 int
    logical_effect_per_observable: list[int]
    # Append the grow block's empty last beat (in_M / in_s_new / in_L_new zero,
    # in_c_idx = the grown cluster only, in_last set); needs fewer than m faults.
    ends_with_empty_beat:          bool = False


def scripted_transactions(geometry: Geometry) -> list[ScriptedCase]:
    """Transactions run first, on a fresh engine, so the interesting scenarios
    do not depend on the seed.  Cell layout (fits banks=4, depth=4):
        offset 0   fault_on_banks_0_and_1, fault_on_banks_2_and_3
        offset 1   the three single-check seeds for the merge
        offset 2   the brand new check of the old+new fault
        offset 3   the m single-check faults of the full-width transaction
    """
    banks = geometry.banks
    if geometry.n_cluster_slots < 6:
        raise ValueError("the scripted cases need at least 6 cluster slots")
    if geometry.depth < 4:
        raise ValueError("the scripted cases need a depth of at least 4")
    if banks < max(4, geometry.faults_per_transaction):
        raise ValueError("the scripted cases need banks >= max(4, m)")

    no_logical_effect = [0] * geometry.n_observables
    fault_on_banks_0_and_1 = fault_from_cells(geometry, [(0, 0), (1, 0)])
    fault_on_banks_2_and_3 = fault_from_cells(geometry, [(2, 0), (3, 0)])

    cases: list[ScriptedCase] = []

    # Every check new: pure extension, lowest row takes the pivot.
    cases.append(ScriptedCase(
        "pure_extension_all_checks_new",
        [0], [fault_on_banks_0_and_1], 0, no_logical_effect))

    # Syndrome bit on the higher (pivot-free) row: the cluster reads not valid.
    syndrome_on_higher_row = 1 << detector_index(3, 0, banks)
    cases.append(ScriptedCase(
        "syndrome_left_on_pivot_free_row_invalid",
        [1], [fault_on_banks_2_and_3], syndrome_on_higher_row,
        no_logical_effect))

    # The same fault again: dependent column, no pivot, stage 3 fast path.
    cases.append(ScriptedCase(
        "no_extension_all_dependent_no_pivot",
        [0], [fault_on_banks_0_and_1], 0, no_logical_effect))

    # And again flipping observable 0: a logical null vector, N_L moves.
    flips_observable_0 = [1] + [0] * (geometry.n_observables - 1)
    cases.append(ScriptedCase(
        "dependent_column_increments_n_logical",
        [0], [fault_on_banks_0_and_1], 0, flips_observable_0))

    # m faults in one transaction: the stage 2 / 3 chains at full depth.
    full_width_faults = [fault_from_cells(geometry, [(bank, 3)])
                         for bank in range(geometry.faults_per_transaction)]
    cases.append(ScriptedCase(
        "full_width_transaction_m_faults",
        [2], full_width_faults, 0, no_logical_effect))

    # An absorbed check and a new one in the same fault.
    cases.append(ScriptedCase(
        "fault_spanning_old_and_new_checks",
        [0], [fault_from_cells(geometry, [(0, 0), (2, 2)])], 0,
        no_logical_effect))

    # Three single-check seeds in distinct banks (the merging fault stays legal).
    seed_check_for_slot_3 = fault_from_cells(geometry, [(0, 1)])
    seed_check_for_slot_4 = fault_from_cells(geometry, [(1, 1)])
    seed_check_for_slot_5 = fault_from_cells(geometry, [(2, 1)])
    for slot, seed_check in ((3, seed_check_for_slot_3),
                             (4, seed_check_for_slot_4),
                             (5, seed_check_for_slot_5)):
        cases.append(ScriptedCase(
            f"seed_slot_{slot}_for_three_way_merge",
            [slot], [seed_check], 0, no_logical_effect))

    # One fault touching all three; only slot 3 named, the closure adds 4 and 5.
    cases.append(ScriptedCase(
        "three_way_merge_from_one_fault",
        [3],
        [seed_check_for_slot_3 | seed_check_for_slot_4 | seed_check_for_slot_5],
        0, no_logical_effect))

    # Empty last beat (must leave the state as the real beats left it): after
    # a new pivot (slot 1 becomes valid here), after a logical dependent beat,
    # and inside a merge.
    single_check_in_slot_1 = fault_from_cells(geometry, [(2, 0)])
    cases.append(ScriptedCase(
        "empty_last_beat_after_new_pivot",
        [1], [single_check_in_slot_1], 0, no_logical_effect,
        ends_with_empty_beat=True))
    cases.append(ScriptedCase(
        "empty_last_beat_after_logical_dependent",
        [0], [fault_on_banks_0_and_1], 0, flips_observable_0,
        ends_with_empty_beat=True))
    cases.append(ScriptedCase(
        "empty_last_beat_in_merge",
        [0], [fault_from_cells(geometry, [(0, 0), (1, 1)])], 0,
        no_logical_effect, ends_with_empty_beat=True))

    return cases


def logical_effect_per_fault(logical_effect_per_observable: list[int],
                             n_faults: int, n_observables: int) -> list[int]:
    """Transpose: model = one word per observable (bit j = fault j flips it),
    hardware = one word per fault (bit l = flips observable l)."""
    return [
        sum(1 << observable
            for observable in range(n_observables)
            if (logical_effect_per_observable[observable] >> fault) & 1)
        for fault in range(n_faults)
    ]


def reabsorption_transaction(rng: random.Random, geometry: Geometry,
                             faults_absorbed_by_slot: dict[int, list[int]]
                             ) -> ScriptedCase | None:
    """Re-absorb faults a slot already holds, forcing dependent columns (no
    pivot, stage 3 fast path, N_L increment with a logical effect); random
    faults are almost always independent.  Exact repeats only: a XOR of two
    banking-legal faults need not be banking-legal."""
    slots_with_history = [slot for slot, faults in faults_absorbed_by_slot.items()
                          if faults]
    if not slots_with_history:
        return None

    slot = rng.choice(slots_with_history)
    available = faults_absorbed_by_slot[slot]
    n_faults = min(rng.randint(1, geometry.faults_per_transaction),
                   len(available))
    fault_check_masks = rng.sample(available, n_faults)

    # Half the time with a logical effect, so N_L moves.
    if rng.random() < 0.5:
        logical_effect_per_observable = [
            sum(1 << fault
                for fault in range(n_faults)
                if rng.random() < 0.5)
            for _ in range(geometry.n_observables)
        ]
    else:
        logical_effect_per_observable = [0] * geometry.n_observables

    return ScriptedCase(f"reabsorb_{n_faults}_faults", [slot],
                        fault_check_masks, 0, logical_effect_per_observable)


def random_transaction(rng: random.Random, geometry: Geometry) -> ScriptedCase:
    """A randomised transaction, legal by construction (a ScriptedCase whose
    label carries the draw)."""
    n_faults = rng.randint(1, geometry.faults_per_transaction)

    # Grow one slot inside its band; occasionally bridge to a slot in another
    # band (the only way a cross-region merge happens).
    primary_slot = rng.randrange(geometry.n_cluster_slots)
    deliberate_cluster_ids = [primary_slot]
    allowed_offsets = offsets_of_region(
        geometry, region_of_cluster_slot(geometry, primary_slot))

    bridging = geometry.n_regions > 1 and rng.random() < 0.2
    if bridging:
        other_slots = [slot for slot in range(geometry.n_cluster_slots)
                       if region_of_cluster_slot(geometry, slot)
                       != region_of_cluster_slot(geometry, primary_slot)]
        bridge_slot = rng.choice(other_slots)
        deliberate_cluster_ids.append(bridge_slot)
        allowed_offsets = allowed_offsets + offsets_of_region(
            geometry, region_of_cluster_slot(geometry, bridge_slot))

    fault_check_masks = [
        random_banking_legal_fault(rng, geometry, allowed_offsets)
        for _ in range(n_faults)
    ]

    touched = union_of_checks(fault_check_masks)
    syndrome_bits = 0
    for detector in range(geometry.detector_index_space):
        if (touched >> detector) & 1 and rng.random() < 0.3:
            syndrome_bits |= 1 << detector

    logical_effect_per_observable = [
        sum(1 << fault
            for fault in range(n_faults)
            if rng.random() < 0.2)
        for _ in range(geometry.n_observables)
    ]

    label = (f"random_{n_faults}_faults_"
             f"{'bridging' if bridging else 'local'}")
    return ScriptedCase(label,
                        deliberate_cluster_ids, fault_check_masks,
                        syndrome_bits, logical_effect_per_observable)


# ---------------------------------------------------------------------------
# driving the model
# ---------------------------------------------------------------------------
@dataclass
class RecordedTransaction:
    """One transaction's hardware inputs, and the model's state after it."""
    label: str

    # first transaction of a shot: the replaying test asserts rst before it
    is_shot_start: bool

    # --- inputs, one entry per fault ---
    fault_check_masks:         list[int]   # in_M
    cluster_id_mask:           int         # the closed id set (exp_c_idx)
    surviving_slot:            int         # in_slot: the cluster being grown
    cluster_id_mask_per_fault: list[int]   # in_c_idx: closed set; only the
                                           # grown slot on an empty beat
    syndrome_bits_per_fault:   list[int]   # in_s_new
    logical_effect_per_fault: list[int]   # in_L_new

    # --- the model's complete state AFTER this transaction ---
    n_logical_errors:                  int        # N_L
    cluster_is_valid:                  bool       # is_valid(participant)
    column_per_detector:               list[int]  # M_T[k]
    pivot_free_mask:                   int        # b
    logical_pivot_mask_per_observable: list[int]  # b_L[l]
    transformed_syndrome:              int        # s'
    detector_mask_per_cluster:         list[int]  # det_mask[c]


def build_transactions(geometry: Geometry) -> list[RecordedTransaction]:
    """Run every transaction through the model, recording inputs and state."""
    rng = random.Random(geometry.seed)
    engine = IncrementalRREFGlobal(geometry.detector_index_space,
                                   geometry.n_observables,
                                   geometry.n_cluster_slots)

    # The random stream is built as consumed (re-absorption needs the history).
    scripted = list(scripted_transactions(geometry))
    total_transactions = len(scripted) + geometry.n_random_transactions
    faults_absorbed_by_slot: dict[int, list[int]] = {}

    # The grow block merges into the grown cluster and never names a merged-away
    # slot again (stage 1 labels the merged checks with the survivor only); the
    # model has no such rule, so live_slot[c] maps every id a case names to the
    # slot it now lives in, and the survivor is the first deliberate id.
    live_slot = list(range(geometry.n_cluster_slots))

    recorded: list[RecordedTransaction] = []
    for index in range(total_transactions):
        if index < len(scripted):
            case = scripted[index]
        else:
            case = None
            if rng.random() < 0.35:
                case = reabsorption_transaction(rng, geometry,
                                                faults_absorbed_by_slot)
            if case is None:
                case = random_transaction(rng, geometry)
            # Some random transactions end with the grow block's empty beat.
            if (len(case.fault_check_masks) < geometry.faults_per_transaction
                    and rng.random() < 0.3):
                case = replace(case, label=case.label + "_empty_last",
                               ends_with_empty_beat=True)
        # A shot boundary clears every cluster (the scripted cases fill the
        # first shot and rely on a fresh state).
        is_shot_start = (index % geometry.transactions_per_shot) == 0
        if is_shot_start and index > 0:
            engine.begin_shot()
            faults_absorbed_by_slot.clear()   # nothing is absorbed any more
            live_slot = list(range(geometry.n_cluster_slots))

        # The empty beat goes through add_columns like any other column.
        fault_check_masks = list(case.fault_check_masks)
        if case.ends_with_empty_beat:
            if len(fault_check_masks) >= geometry.faults_per_transaction:
                raise ValueError(f"{case.label}: no room for the empty beat")
            fault_check_masks.append(0)

        deliberate_live_ids = [live_slot[c] for c in case.deliberate_cluster_ids]
        grown_cluster = deliberate_live_ids[0]
        cluster_ids = sorted({live_slot[c] for c in
                              close_cluster_ids_over_touched_clusters(
                                  deliberate_live_ids, fault_check_masks,
                                  engine.det_mask, geometry.n_cluster_slots)})

        n_faults = len(fault_check_masks)

        # Each fault brings the syndrome bits of its own checks (stage 1
        # accumulates them; the union is the transaction's s_new).
        syndrome_bits_per_fault = [case.syndrome_bits & check_mask
                                   for check_mask in fault_check_masks]

        cluster_id_mask = sum(1 << cluster for cluster in cluster_ids)
        # The empty beat names only the grown cluster.
        grown_cluster_bit = 1 << grown_cluster
        cluster_id_mask_per_fault = [
            cluster_id_mask if check_mask else grown_cluster_bit
            for check_mask in fault_check_masks]

        engine.add_columns(cluster_ids, fault_check_masks,
                           case.syndrome_bits,
                           case.logical_effect_per_observable)

        # every participant (and what was merged into it) now lives in the grown cluster
        for slot in range(geometry.n_cluster_slots):
            if live_slot[slot] in cluster_ids:
                live_slot[slot] = grown_cluster

        # Record what each participant now holds, for later re-absorption.
        for cluster in cluster_ids:
            absorbed = faults_absorbed_by_slot.setdefault(cluster, [])
            for check_mask in fault_check_masks:
                if check_mask and check_mask not in absorbed:
                    absorbed.append(check_mask)

        recorded.append(RecordedTransaction(
            label=case.label,
            is_shot_start=is_shot_start,
            fault_check_masks=fault_check_masks,
            cluster_id_mask=cluster_id_mask,
            surviving_slot=grown_cluster,
            cluster_id_mask_per_fault=cluster_id_mask_per_fault,
            syndrome_bits_per_fault=syndrome_bits_per_fault,
            logical_effect_per_fault=logical_effect_per_fault(
                case.logical_effect_per_observable, n_faults,
                geometry.n_observables),
            n_logical_errors=engine.N_L,
            cluster_is_valid=engine.is_valid(cluster_ids[0]),
            column_per_detector=list(engine.M_T),
            pivot_free_mask=engine.b,
            logical_pivot_mask_per_observable=list(engine.b_L),
            transformed_syndrome=engine.s_prime,
            detector_mask_per_cluster=list(engine.det_mask),
        ))

    return recorded


# ---------------------------------------------------------------------------
# writing the vector set
# ---------------------------------------------------------------------------
# Indexing contract (flat files, one value per line, strides from the manifest):
#   fault f of transaction t   ->  line  sum(n_faults[0..t-1]) + f   (txn_n_faults.mem)
#   b_L[l]        after t      ->  line  t*n_observables + l
#   det_mask[c]   after t      ->  line  t*n_cluster_slots + c
#   M_T[k]        after t      ->  line  t*detector_index_space + k
N_LOGICAL_COUNTER_BITS = 32


def build_vector_files(geometry: Geometry,
                       transactions: list[RecordedTransaction]
                       ) -> dict[str, list[str]]:
    """Every .mem file's lines, keyed by filename."""
    width          = geometry.detector_index_space
    n_slots        = geometry.n_cluster_slots
    n_observables  = geometry.n_observables

    files: dict[str, list[str]] = {name: [] for name in (
        "txn_n_faults", "txn_shot_start",
        "in_M", "in_c_idx", "in_slot", "in_s_new", "in_L_new", "in_last",
        "exp_n_logical", "exp_cluster_valid", "exp_c_idx",
        "exp_b", "exp_s_prime", "exp_b_L", "exp_det_mask", "exp_M_T")}

    faults_count_bits = max(1, (geometry.faults_per_transaction).bit_length())
    slot_bits         = max(1, (n_slots - 1).bit_length())

    for transaction in transactions:
        n_faults = len(transaction.fault_check_masks)

        files["txn_n_faults"].append(
            format_binary_mem_line(n_faults, faults_count_bits))
        files["txn_shot_start"].append(
            format_binary_mem_line(int(transaction.is_shot_start), 1))

        # in_slot: the surviving (grown) slot, the same on every beat.
        for fault in range(n_faults):
            files["in_slot"].append(format_binary_mem_line(
                transaction.surviving_slot, slot_bits))
            files["in_M"].append(format_binary_mem_line(
                transaction.fault_check_masks[fault], width))
            files["in_c_idx"].append(format_binary_mem_line(
                transaction.cluster_id_mask_per_fault[fault], n_slots))
            files["in_s_new"].append(format_binary_mem_line(
                transaction.syndrome_bits_per_fault[fault], width))
            files["in_L_new"].append(format_binary_mem_line(
                transaction.logical_effect_per_fault[fault], n_observables))
            files["in_last"].append(format_binary_mem_line(
                int(fault == n_faults - 1), 1))

        files["exp_n_logical"].append(format_binary_mem_line(
            transaction.n_logical_errors, N_LOGICAL_COUNTER_BITS))
        files["exp_cluster_valid"].append(format_binary_mem_line(
            int(transaction.cluster_is_valid), 1))
        files["exp_c_idx"].append(format_binary_mem_line(
            transaction.cluster_id_mask, n_slots))
        files["exp_b"].append(format_binary_mem_line(
            transaction.pivot_free_mask, width))
        files["exp_s_prime"].append(format_binary_mem_line(
            transaction.transformed_syndrome, width))

        for observable in range(n_observables):
            files["exp_b_L"].append(format_binary_mem_line(
                transaction.logical_pivot_mask_per_observable[observable],
                width))
        for cluster in range(n_slots):
            files["exp_det_mask"].append(format_binary_mem_line(
                transaction.detector_mask_per_cluster[cluster], width))
        for detector in range(width):
            files["exp_M_T"].append(format_binary_mem_line(
                transaction.column_per_detector[detector], width))

    return files


def build_manifest(geometry: Geometry, set_name: str,
                   transactions: list[RecordedTransaction],
                   files: dict[str, list[str]]) -> dict:
    """Geometry, counts, and a per-file inventory the readers check against."""
    return {
        "set_name":               set_name,
        "mem_format":             "bin",
        "banks":                  geometry.banks,
        "depth":                  geometry.depth,
        "detector_index_space":   geometry.detector_index_space,
        "faults_per_transaction": geometry.faults_per_transaction,
        "n_cluster_slots":        geometry.n_cluster_slots,
        "n_observables":          geometry.n_observables,
        "n_logical_counter_bits": N_LOGICAL_COUNTER_BITS,
        "transactions_per_shot":  geometry.transactions_per_shot,
        "n_regions":              geometry.n_regions,
        "seed":                   geometry.seed,
        "n_transactions":         len(transactions),
        "n_faults_total":         sum(len(t.fault_check_masks)
                                      for t in transactions),
        # Line counts let a reader fail loudly on a truncated or stale set.
        "file_line_counts":       {name: len(lines)
                                   for name, lines in sorted(files.items())},
        # diagnostics only
        "transaction_labels":     [t.label for t in transactions],
    }


def write_vector_set(out_dir: str, set_name: str, geometry: Geometry) -> dict:
    transactions = build_transactions(geometry)
    files        = build_vector_files(geometry, transactions)
    manifest     = build_manifest(geometry, set_name, transactions, files)

    os.makedirs(out_dir, exist_ok=True)
    for name, lines in files.items():
        with open(os.path.join(out_dir, "rref_" + name + ".mem"), "w") as handle:
            handle.write("\n".join(lines) + "\n")
    with open(os.path.join(out_dir, "manifest.json"), "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    return manifest


def check_vector_set(vectors_dir: str) -> bool:
    """Regenerate from the manifest's set name and diff against the disk
    (catches committed vectors of an old model)."""
    with open(os.path.join(vectors_dir, "manifest.json")) as handle:
        stored_manifest = json.load(handle)

    set_name = stored_manifest["set_name"]
    if set_name not in VECTOR_SETS:
        print(f"FAIL: manifest names an unknown set {set_name!r}")
        return False

    geometry     = VECTOR_SETS[set_name]
    transactions = build_transactions(geometry)
    files        = build_vector_files(geometry, transactions)
    manifest     = build_manifest(geometry, set_name, transactions, files)

    ok = True
    if manifest != stored_manifest:
        print("FAIL: manifest.json differs from a fresh generation")
        ok = False
    for name, lines in sorted(files.items()):
        path = os.path.join(vectors_dir, "rref_" + name + ".mem")
        if not os.path.exists(path):
            print(f"FAIL: rref_{name}.mem is missing")
            ok = False
            continue
        with open(path) as handle:
            stored = handle.read().splitlines()
        if stored != lines:
            first = next((i for i, (a, b) in enumerate(zip(stored, lines))
                          if a != b), min(len(stored), len(lines)))
            print(f"FAIL: rref_{name}.mem differs, first at line {first} "
                  f"({len(stored)} stored vs {len(lines)} fresh)")
            ok = False
    return ok


def round_trip_vector_set(vectors_dir: str) -> bool:
    """Read the files back through the indexing contract, as the C++ test and
    the SV testbench do, and replay them through the model (catches a layout
    mistake, which check_vector_set cannot)."""
    def read_lines(name: str) -> list[str]:
        with open(os.path.join(vectors_dir, "rref_" + name + ".mem")) as handle:
            return handle.read().split()

    with open(os.path.join(vectors_dir, "manifest.json")) as handle:
        manifest = json.load(handle)

    width         = manifest["detector_index_space"]
    n_slots       = manifest["n_cluster_slots"]
    n_observables = manifest["n_observables"]

    for name, expected_lines in manifest["file_line_counts"].items():
        if len(read_lines(name)) != expected_lines:
            print(f"FAIL: rref_{name}.mem has the wrong line count")
            return False

    faults_per_transaction = [int(x, 2) for x in read_lines("txn_n_faults")]
    shot_start   = [int(x, 2) for x in read_lines("txn_shot_start")]
    in_M         = read_lines("in_M")
    in_c_idx     = read_lines("in_c_idx")
    in_s_new     = read_lines("in_s_new")
    in_L_new     = read_lines("in_L_new")
    in_last      = read_lines("in_last")
    exp_M_T      = read_lines("exp_M_T")
    exp_b        = read_lines("exp_b")
    exp_s_prime  = read_lines("exp_s_prime")
    exp_b_L      = read_lines("exp_b_L")
    exp_det_mask = read_lines("exp_det_mask")
    exp_n_logical     = read_lines("exp_n_logical")
    exp_cluster_valid = read_lines("exp_cluster_valid")

    engine = IncrementalRREFGlobal(width, n_observables, n_slots)
    first_fault = 0

    for transaction, n_faults in enumerate(faults_per_transaction):
        if shot_start[transaction] and transaction > 0:
            engine.begin_shot()

        fault_check_masks = [int(in_M[first_fault + f], 2)
                             for f in range(n_faults)]
        # The id set is the OR over the beats.
        cluster_id_mask = 0
        for f in range(n_faults):
            cluster_id_mask |= int(in_c_idx[first_fault + f], 2)

        syndrome_bits = 0
        for f in range(n_faults):
            syndrome_bits |= int(in_s_new[first_fault + f], 2)

        if int(in_last[first_fault + n_faults - 1], 2) != 1 or any(
                int(in_last[first_fault + f], 2) != 0
                for f in range(n_faults - 1)):
            print(f"FAIL: in_last is not set on exactly the final fault of "
                  f"transaction {transaction}")
            return False

        # Undo the transpose: per fault -> per observable.
        per_fault = [int(in_L_new[first_fault + f], 2) for f in range(n_faults)]
        logical_effect_per_observable = [
            sum(1 << f for f in range(n_faults) if (per_fault[f] >> l) & 1)
            for l in range(n_observables)
        ]

        cluster_ids = [c for c in range(n_slots) if (cluster_id_mask >> c) & 1]
        engine.add_columns(cluster_ids, fault_check_masks, syndrome_bits,
                           logical_effect_per_observable)

        mismatches = []
        if engine.N_L != int(exp_n_logical[transaction], 2):
            mismatches.append("N_L")
        if engine.is_valid(cluster_ids[0]) != bool(
                int(exp_cluster_valid[transaction], 2)):
            mismatches.append("cluster_valid")
        if engine.b != int(exp_b[transaction], 2):
            mismatches.append("b")
        if engine.s_prime != int(exp_s_prime[transaction], 2):
            mismatches.append("s_prime")
        for l in range(n_observables):
            if engine.b_L[l] != int(exp_b_L[transaction * n_observables + l], 2):
                mismatches.append(f"b_L[{l}]")
        for c in range(n_slots):
            if engine.det_mask[c] != int(
                    exp_det_mask[transaction * n_slots + c], 2):
                mismatches.append(f"det_mask[{c}]")
        for k in range(width):
            if engine.M_T[k] != int(exp_M_T[transaction * width + k], 2):
                mismatches.append(f"M_T[{k}]")

        if mismatches:
            label = manifest["transaction_labels"][transaction]
            print(f"FAIL: transaction {transaction} ({label}): "
                  f"{', '.join(mismatches[:6])}")
            return False

        first_fault += n_faults

    if first_fault != manifest["n_faults_total"]:
        print("FAIL: n_faults_total does not match the per-transaction counts")
        return False
    return True


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--set", choices=sorted(VECTOR_SETS),
                        help="vector set to generate")
    parser.add_argument("--out-dir",
                        help="destination (default: ./vectors/<set>)")
    parser.add_argument("--check", metavar="VECTORS_DIR",
                        help="verify a set still matches the model, then exit")
    args = parser.parse_args()

    if args.check:
        # Still what the model produces, and reads back through its own layout.
        fresh = check_vector_set(args.check)
        if not fresh:
            print(f"{args.check}: STALE — regenerate with --set")
            return 1
        if not round_trip_vector_set(args.check):
            print(f"{args.check}: LAYOUT ERROR — the files do not replay")
            return 1
        print(f"{args.check}: up to date with the model, and replays correctly")
        return 0

    if not args.set:
        parser.error("one of --set or --check is required")

    out_dir = args.out_dir or os.path.join(os.path.dirname(__file__),
                                           "vectors", args.set)
    manifest = write_vector_set(out_dir, args.set, VECTOR_SETS[args.set])
    print(f"{out_dir}: {manifest['n_transactions']} transactions, "
          f"{manifest['n_faults_total']} faults, "
          f"width {manifest['detector_index_space']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
