"""
test_rref_bitslice.py - IncrementalRREFBitslice against the reference
IncrementalRREFBatch (algorithms/incremental_rref_batch.py).

After every add_column / add_columns / merge the bitslice state (via
to_numpy()) must equal the reference element for element: explicit edge
cases plus hypothesis sequences and merges.  Layer 4 checks L_rows and
Z_logical_flips (not in the reference) against a dense L @ z mod 2 oracle.
Runs under pytest or as a script.
"""

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))            # algorithms/pge_jit
sys.path.insert(0, str(_HERE.parent.parent))     # algorithms

import numpy as np
from hypothesis import given, settings, strategies as st, HealthCheck

from incremental_rref_batch    import IncrementalRREFBatch    # type: ignore
from incremental_rref_bitslice import IncrementalRREFBitslice  # type: ignore


# Equivalence assertion

def assert_state_equivalent(bs: IncrementalRREFBitslice,
                            ref: IncrementalRREFBatch,
                            label: str = "") -> None:
    """Assert bitslice and reference have identical RREF state."""
    snap = bs.to_numpy()
    prefix = f"[{label}] " if label else ""

    assert snap['n_checks'] == ref.n_checks, (
        f"{prefix}n_checks mismatch: {snap['n_checks']} vs {ref.n_checks}"
    )
    assert snap['n_bits'] == ref.n_bits, (
        f"{prefix}n_bits mismatch: {snap['n_bits']} vs {ref.n_bits}"
    )
    assert np.array_equal(snap['T'], ref.T), (
        f"{prefix}T mismatch\nbitslice:\n{snap['T']}\nref:\n{ref.T}"
    )
    assert np.array_equal(snap['U'], ref.U), (
        f"{prefix}U mismatch\nbitslice:\n{snap['U']}\nref:\n{ref.U}"
    )
    assert np.array_equal(snap['H'], ref.H), (
        f"{prefix}H mismatch\nbitslice:\n{snap['H']}\nref:\n{ref.H}"
    )
    assert np.array_equal(snap['s'], ref.s), (
        f"{prefix}s mismatch: {snap['s']} vs {ref.s}"
    )
    assert np.array_equal(snap['s_prime'], ref.s_prime), (
        f"{prefix}s_prime mismatch: {snap['s_prime']} vs {ref.s_prime}"
    )
    assert snap['pivot_map'] == ref.pivot_map, (
        f"{prefix}pivot_map mismatch: {snap['pivot_map']} vs {ref.pivot_map}"
    )

    # Z as a multiset: the bitslice keeps logical / stabiliser buffers, so
    # its insertion order differs from the reference's single list.
    def _z_multiset(zs):
        return sorted(z.tobytes() for z in zs)

    assert len(snap['Z']) == len(ref.Z), (
        f"{prefix}|Z| mismatch: {len(snap['Z'])} vs {len(ref.Z)}"
    )
    assert _z_multiset(snap['Z']) == _z_multiset(ref.Z), (
        f"{prefix}Z multiset mismatch\n"
        f"  bitslice: {[z.tolist() for z in snap['Z']]}\n"
        f"  ref     : {[z.tolist() for z in ref.Z]}"
    )


def assert_is_valid_equivalent(bs: IncrementalRREFBitslice,
                               ref: IncrementalRREFBatch) -> None:
    assert bs.is_valid() == ref.is_valid(), (
        f"is_valid mismatch: bitslice={bs.is_valid()}, ref={ref.is_valid()}"
    )


# Scenario builders: hypothesis picks a seed and shape parameters, the
# chained add_columns inputs are drawn deterministically from the seed.

def _draw_columns_and_s_extra(rng: np.random.Generator,
                              current_n_checks: int,
                              max_new_checks: int,
                              max_k: int):
    """Draw a valid (columns, s_extra) pair: max column length ==
    current_n_checks + n_new, s_extra None iff n_new == 0 else length n_new."""
    if current_n_checks == 0:
        n_new = int(rng.integers(1, max_new_checks + 1))
    else:
        n_new = int(rng.integers(0, max_new_checks + 1))

    max_len = current_n_checks + n_new
    k = int(rng.integers(1, max_k + 1))

    # Force one column to reach max_len so the implicit n_new is realised.
    long_idx = int(rng.integers(0, k))

    columns = []
    for j in range(k):
        if j == long_idx:
            col_len = max_len
        else:
            col_len = int(rng.integers(current_n_checks, max_len + 1))
        col = rng.integers(0, 2, size=col_len, dtype=np.uint8)
        columns.append(col)

    s_extra = rng.integers(0, 2, size=n_new, dtype=np.uint8) if n_new > 0 else None
    return columns, s_extra


def _build_cluster_pair(seed: int, free_region_store: bool, n_steps: int,
                        max_new_checks: int = 3, max_k: int = 3):
    """Build matched pairs of (bitslice, reference) via the same RNG draws."""
    rng = np.random.default_rng(seed)
    bs  = IncrementalRREFBitslice(free_region_store=free_region_store)
    ref = IncrementalRREFBatch   (free_region_store=free_region_store)
    for step in range(n_steps):
        cols, s_ex = _draw_columns_and_s_extra(rng, bs.n_checks,
                                                max_new_checks, max_k)
        bs .add_columns([c.copy() for c in cols],
                        None if s_ex is None else s_ex.copy())
        ref.add_columns([c.copy() for c in cols],
                        None if s_ex is None else s_ex.copy())
        assert_state_equivalent(bs, ref, label=f"build step {step}")
    return bs, ref


# Explicit unit tests

def test_empty_construction():
    """Newly constructed objects compare equal."""
    bs  = IncrementalRREFBitslice()
    ref = IncrementalRREFBatch  ()
    assert_state_equivalent(bs, ref, label="empty")
    assert_is_valid_equivalent(bs, ref)


def test_single_column_single_row():
    """The smallest non-trivial case: one column, one new row."""
    bs  = IncrementalRREFBitslice()
    ref = IncrementalRREFBatch  ()
    col = np.array([1], dtype=np.uint8)
    s_extra = np.array([1], dtype=np.uint8)
    bs .add_columns([col.copy()], s_extra.copy())
    ref.add_columns([col.copy()], s_extra.copy())
    assert_state_equivalent(bs, ref, label="single col")
    assert_is_valid_equivalent(bs, ref)


def test_dependent_column_via_duplicate():
    """Add the same column twice: the second is dependent."""
    bs  = IncrementalRREFBitslice()
    ref = IncrementalRREFBatch  ()
    c1 = np.array([1, 0, 1], dtype=np.uint8)
    s_extra = np.array([0, 0, 1], dtype=np.uint8)

    bs .add_columns([c1.copy()], s_extra.copy())
    ref.add_columns([c1.copy()], s_extra.copy())
    assert_state_equivalent(bs, ref, label="after first col")

    bs .add_columns([c1.copy()])
    ref.add_columns([c1.copy()])
    assert_state_equivalent(bs, ref, label="after duplicate (dep)")
    assert len(ref.Z) == 1


def test_three_columns_xor_relation():
    """c2 = c0 XOR c1; null vector should encode this."""
    bs  = IncrementalRREFBitslice()
    ref = IncrementalRREFBatch  ()
    c0 = np.array([1, 0, 1], dtype=np.uint8)
    c1 = np.array([0, 1, 1], dtype=np.uint8)
    c2 = (c0 ^ c1).astype(np.uint8)            # dependent on c0 and c1
    s_extra = np.array([1, 0, 0], dtype=np.uint8)

    bs .add_columns([c0.copy(), c1.copy(), c2.copy()], s_extra.copy())
    ref.add_columns([c0.copy(), c1.copy(), c2.copy()], s_extra.copy())
    assert_state_equivalent(bs, ref, label="xor batch")
    assert len(ref.Z) == 1


def test_free_region_store_true_batch():
    """Same data, free_region_store=True path."""
    bs  = IncrementalRREFBitslice(free_region_store=True)
    ref = IncrementalRREFBatch  (free_region_store=True)
    c0 = np.array([1, 0, 1], dtype=np.uint8)
    c1 = np.array([0, 1, 1], dtype=np.uint8)
    c2 = (c0 ^ c1).astype(np.uint8)
    s_extra = np.array([1, 0, 0], dtype=np.uint8)
    bs .add_columns([c0.copy(), c1.copy(), c2.copy()], s_extra.copy())
    ref.add_columns([c0.copy(), c1.copy(), c2.copy()], s_extra.copy())
    assert_state_equivalent(bs, ref, label="frs=True")


def test_add_column_then_add_columns():
    """Mix single add_column and batch add_columns on the same instance."""
    bs  = IncrementalRREFBitslice()
    ref = IncrementalRREFBatch  ()
    c0 = np.array([1, 1, 0], dtype=np.uint8)
    bs .add_column(c0.copy(), np.array([0, 1, 0], dtype=np.uint8))
    ref.add_column(c0.copy(), np.array([0, 1, 0], dtype=np.uint8))
    assert_state_equivalent(bs, ref, label="after add_column")

    c1 = np.array([0, 1, 1], dtype=np.uint8)
    c2 = np.array([1, 0, 1], dtype=np.uint8)
    bs .add_columns([c1.copy(), c2.copy()])
    ref.add_columns([c1.copy(), c2.copy()])
    assert_state_equivalent(bs, ref, label="after add_columns")


def test_merge_no_connecting_edges():
    """Merge two clusters with no connecting edges (pure block-diagonal)."""
    bs1, ref1 = _build_cluster_pair(seed=1, free_region_store=False, n_steps=2)
    bs2, ref2 = _build_cluster_pair(seed=2, free_region_store=False, n_steps=2)
    merged_bs  = IncrementalRREFBitslice.merge(bs1, bs2, [], None)
    merged_ref = IncrementalRREFBatch  .merge(ref1, ref2, [], None)
    assert_state_equivalent(merged_bs, merged_ref, label="merge empty")
    assert_is_valid_equivalent(merged_bs, merged_ref)


def test_merge_with_connecting_edge_no_new_rows():
    """Merge with a single connecting fault that introduces no new check rows."""
    bs1, ref1 = _build_cluster_pair(seed=3, free_region_store=False, n_steps=2)
    bs2, ref2 = _build_cluster_pair(seed=4, free_region_store=False, n_steps=2)
    n_total = bs1.n_checks + bs2.n_checks
    edge = np.zeros(n_total, dtype=np.uint8)
    edge[0] = 1
    edge[bs1.n_checks] = 1                          # connects c1's row 0 to c2's row 0
    merged_bs  = IncrementalRREFBitslice.merge(bs1, bs2, [edge.copy()], None)
    merged_ref = IncrementalRREFBatch  .merge(ref1, ref2, [edge.copy()], None)
    assert_state_equivalent(merged_bs, merged_ref, label="merge 1 edge")


def test_verify_runs_clean_on_random_inputs():
    """Bitslice's own verify() must pass on a hand-built random sequence."""
    rng = np.random.default_rng(42)
    bs = IncrementalRREFBitslice()
    for _ in range(8):
        cols, s_ex = _draw_columns_and_s_extra(rng, bs.n_checks,
                                                max_new_checks=3, max_k=3)
        bs.add_columns([c.copy() for c in cols],
                       None if s_ex is None else s_ex.copy())
        bs.verify()


# Property-based tests

# Bounded examples, no deadline (dense conversions can be slow).
_DEFAULT = settings(
    max_examples=120,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


@_DEFAULT
@given(
    free_region_store=st.booleans(),
    seq_len=st.integers(min_value=1, max_value=6),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_random_add_columns_sequences(free_region_store, seq_len, seed):
    """Random add_columns sequence; state equality after each call."""
    rng = np.random.default_rng(seed)
    bs  = IncrementalRREFBitslice(free_region_store=free_region_store)
    ref = IncrementalRREFBatch   (free_region_store=free_region_store)

    for step in range(seq_len):
        cols, s_ex = _draw_columns_and_s_extra(
            rng, bs.n_checks, max_new_checks=3, max_k=3,
        )
        bs .add_columns([c.copy() for c in cols],
                        None if s_ex is None else s_ex.copy())
        ref.add_columns([c.copy() for c in cols],
                        None if s_ex is None else s_ex.copy())
        assert_state_equivalent(
            bs, ref,
            label=f"frs={free_region_store} seed={seed} step={step}",
        )
        assert_is_valid_equivalent(bs, ref)


@_DEFAULT
@given(
    free_region_store=st.booleans(),
    n1_steps=st.integers(min_value=1, max_value=4),
    n2_steps=st.integers(min_value=1, max_value=4),
    n_connecting=st.integers(min_value=0, max_value=3),
    seed_a=st.integers(min_value=0, max_value=10_000),
    seed_b=st.integers(min_value=0, max_value=10_000),
    seed_edges=st.integers(min_value=0, max_value=10_000),
)
def test_random_merge(free_region_store, n1_steps, n2_steps, n_connecting,
                      seed_a, seed_b, seed_edges):
    """Build two clusters, merge with random connecting edges, compare."""
    bs1, ref1 = _build_cluster_pair(seed_a, free_region_store, n1_steps)
    bs2, ref2 = _build_cluster_pair(seed_b, free_region_store, n2_steps)

    combined_n_checks = bs1.n_checks + bs2.n_checks
    rng = np.random.default_rng(seed_edges)

    if n_connecting == 0:
        connecting_edges = []
        connecting_syndromes = None
    else:
        n_new = int(rng.integers(0, 3))
        max_len = combined_n_checks + n_new
        long_idx = int(rng.integers(0, n_connecting)) if n_new > 0 else None
        connecting_edges = []
        for j in range(n_connecting):
            if j == long_idx:
                edge_len = max_len
            else:
                edge_len = int(rng.integers(combined_n_checks, max_len + 1))
            edge = rng.integers(0, 2, size=edge_len, dtype=np.uint8)
            connecting_edges.append(edge)
        if n_new > 0:
            s_extra = rng.integers(0, 2, size=n_new, dtype=np.uint8)
            connecting_syndromes = [None] * n_connecting
            # One entry covering all new rows is valid: merge concatenates non-None entries.
            connecting_syndromes[0] = s_extra
        else:
            connecting_syndromes = None

    merged_bs  = IncrementalRREFBitslice.merge(
        bs1, bs2,
        [e.copy() for e in connecting_edges],
        None if connecting_syndromes is None else [
            None if s is None else s.copy() for s in connecting_syndromes
        ],
    )
    merged_ref = IncrementalRREFBatch  .merge(
        ref1, ref2,
        [e.copy() for e in connecting_edges],
        None if connecting_syndromes is None else [
            None if s is None else s.copy() for s in connecting_syndromes
        ],
    )
    assert_state_equivalent(
        merged_bs, merged_ref,
        label=f"merge frs={free_region_store} seed_e={seed_edges}",
    )
    assert_is_valid_equivalent(merged_bs, merged_ref)


# Layer 4: L_rows and Z_logical_flips with n_logical > 0 (no reference;
# checked against a dense L @ z mod 2 oracle)

def _draw_columns_s_extra_and_L(rng: np.random.Generator,
                                current_n_checks: int,
                                n_logical: int,
                                max_new_checks: int = 3,
                                max_k: int = 3):
    """Like _draw_columns_and_s_extra but also returns the per-fault L columns."""
    cols, s_ex = _draw_columns_and_s_extra(
        rng, current_n_checks, max_new_checks=max_new_checks, max_k=max_k,
    )
    n_cols = len(cols)
    L_cols_uint8 = rng.integers(0, 2, size=(n_logical, n_cols), dtype=np.uint8)
    return cols, s_ex, L_cols_uint8


def _L_cols_to_L_rows_new(L_cols_uint8: np.ndarray) -> list[int]:
    """Translate a dense (n_logical, n_cols) uint8 L slice into row bitstrings."""
    n_logical, n_cols = L_cols_uint8.shape
    L_rows_new: list[int] = []
    for i in range(n_logical):
        v = 0
        for k in range(n_cols):
            if L_cols_uint8[i, k]:
                v |= 1 << k
        L_rows_new.append(v)
    return L_rows_new


def _stack_L_dense(per_call_L_cols: list[np.ndarray]) -> np.ndarray:
    """Concatenate (n_logical, k_i) blocks across calls into one (n_logical, n_bits)."""
    if not per_call_L_cols:
        return np.zeros((0, 0), dtype=np.uint8)
    return np.concatenate(per_call_L_cols, axis=1).astype(np.uint8)


def _assert_logical_invariants(bs: IncrementalRREFBitslice,
                               L_dense_ref: np.ndarray,
                               label: str) -> None:
    """Cross-check L_rows, Z_logical_flips, and the partition against a dense oracle."""
    snap = bs.to_numpy()

    assert np.array_equal(snap['L'], L_dense_ref), (
        f"[{label}] L_rows mismatch\nbitslice L:\n{snap['L']}\nexpected:\n{L_dense_ref}"
    )

    n_logical = bs.n_logical
    zero_flip = np.zeros(n_logical, dtype=np.uint8)
    for k, (z, flip) in enumerate(zip(snap['Z_logical_errors'], snap['Z_logical_flips'])):
        expected = (L_dense_ref @ z) % 2
        assert np.array_equal(flip, expected), (
            f"[{label}] Z_logical_flips[{k}]={flip.tolist()} != (L @ z) mod 2 = {expected.tolist()}"
        )
        assert not np.array_equal(expected, zero_flip), (
            f"[{label}] Z_logical_errors[{k}] has zero flip (should be stabilizer)"
        )

    for k, z in enumerate(snap['Z_stabilizers']):
        lhs = (L_dense_ref @ z) % 2
        assert np.array_equal(lhs, zero_flip), (
            f"[{label}] Z_stabilizers[{k}] has nonzero flip {lhs.tolist()}"
        )

    assert bs.n_logical_errors == len(snap['Z_logical_errors'])
    assert bs.n_stabilizers    == len(snap['Z_stabilizers'])
    assert bs.n_null_basis     == bs.n_logical_errors + bs.n_stabilizers


def test_4a_n_logical_zero_is_no_op():
    """With n_logical=0, every z lands in Z_stabilizers and Z_logical_flips stays empty."""
    bs = IncrementalRREFBitslice(n_logical=0)
    rng = np.random.default_rng(42)
    for _ in range(4):
        cols, s_ex = _draw_columns_and_s_extra(rng, bs.n_checks, max_new_checks=3, max_k=3)
        bs.add_columns(cols, s_ex)
    assert bs.n_logical_errors == 0
    assert len(bs.Z_logical_flips) == 0
    assert bs.n_null_basis == bs.n_stabilizers


def test_4b_explicit_logical_partition_small():
    """c2 = c0 + c1: the lone null vector is logical or stabiliser depending on L."""
    c0 = np.array([1, 0, 1], dtype=np.uint8)
    c1 = np.array([0, 1, 1], dtype=np.uint8)
    c2 = (c0 ^ c1).astype(np.uint8)
    s  = np.array([0, 0, 0], dtype=np.uint8)

    # L = [[1, 0, 1]]: flip = L @ [1,1,1] = 0, stabiliser
    bs = IncrementalRREFBitslice(n_logical=1)
    L_rows_new = _L_cols_to_L_rows_new(np.array([[1, 0, 1]], dtype=np.uint8))
    bs.add_columns([c0, c1, c2], s, L_rows_new=L_rows_new)
    assert bs.n_logical_errors == 0
    assert bs.n_stabilizers    == 1

    # L = [[1, 0, 0]]: flip = 1, logical error
    bs = IncrementalRREFBitslice(n_logical=1)
    L_rows_new = _L_cols_to_L_rows_new(np.array([[1, 0, 0]], dtype=np.uint8))
    bs.add_columns([c0, c1, c2], s, L_rows_new=L_rows_new)
    assert bs.n_logical_errors == 1
    assert bs.n_stabilizers    == 0
    assert bs.Z_logical_flips[0] == 1


@_DEFAULT
@given(
    free_region_store=st.booleans(),
    n_logical=st.integers(min_value=1, max_value=4),
    seq_len=st.integers(min_value=1, max_value=5),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_4c_random_L_propagation_and_flips(free_region_store, n_logical, seq_len, seed):
    """Random add_columns sequence with n_logical > 0: L_rows, flips and the
    partition agree with the dense oracle after every step."""
    rng = np.random.default_rng(seed)
    bs = IncrementalRREFBitslice(
        free_region_store=free_region_store, n_logical=n_logical,
    )
    per_call_L_cols: list[np.ndarray] = []

    for step in range(seq_len):
        cols, s_ex, L_cols_uint8 = _draw_columns_s_extra_and_L(
            rng, bs.n_checks, n_logical, max_new_checks=3, max_k=3,
        )
        L_rows_new = _L_cols_to_L_rows_new(L_cols_uint8)

        bs.add_columns(cols, s_ex, L_rows_new=L_rows_new)
        per_call_L_cols.append(L_cols_uint8)
        L_dense_ref = _stack_L_dense(per_call_L_cols)

        _assert_logical_invariants(
            bs, L_dense_ref,
            label=f"frs={free_region_store} nL={n_logical} seed={seed} step={step}",
        )


@_DEFAULT
@given(
    free_region_store=st.booleans(),
    n_logical=st.integers(min_value=1, max_value=3),
    seed=st.integers(min_value=0, max_value=10_000),
)
def test_4d_merge_preserves_L_and_flips(free_region_store, n_logical, seed):
    """Merge two clusters with random L and connecting edges carrying their own
    L segment; the merged L_rows / flips / partition match the dense oracle."""
    rng = np.random.default_rng(seed)

    def _build(steps):
        bs = IncrementalRREFBitslice(
            free_region_store=free_region_store, n_logical=n_logical,
        )
        per_call_L: list[np.ndarray] = []
        for _ in range(steps):
            cols, s_ex, L_cols_uint8 = _draw_columns_s_extra_and_L(
                rng, bs.n_checks, n_logical, max_new_checks=2, max_k=2,
            )
            L_rows_new = _L_cols_to_L_rows_new(L_cols_uint8)
            bs.add_columns(cols, s_ex, L_rows_new=L_rows_new)
            per_call_L.append(L_cols_uint8)
        return bs, _stack_L_dense(per_call_L)

    bs1, L1_dense = _build(int(rng.integers(1, 3)))
    bs2, L2_dense = _build(int(rng.integers(1, 3)))

    combined_n_checks = bs1.n_checks + bs2.n_checks

    n_connecting = int(rng.integers(0, 3))
    if n_connecting == 0:
        connecting_edges = []
        connecting_syndromes = None
        L_rows_new_conn = None
        L_conn_dense = np.zeros((n_logical, 0), dtype=np.uint8)
    else:
        n_new = int(rng.integers(0, 3))
        max_len = combined_n_checks + n_new
        long_idx = int(rng.integers(0, n_connecting)) if n_new > 0 else None
        connecting_edges = []
        for j in range(n_connecting):
            edge_len = (
                max_len if j == long_idx
                else int(rng.integers(combined_n_checks, max_len + 1))
            )
            edge = rng.integers(0, 2, size=edge_len, dtype=np.uint8)
            connecting_edges.append(edge)
        if n_new > 0:
            s_extra = rng.integers(0, 2, size=n_new, dtype=np.uint8)
            connecting_syndromes = [None] * n_connecting
            connecting_syndromes[0] = s_extra
        else:
            connecting_syndromes = None

        L_conn_dense = rng.integers(0, 2, size=(n_logical, n_connecting), dtype=np.uint8)
        L_rows_new_conn = _L_cols_to_L_rows_new(L_conn_dense)

    # Expected merged L_dense = [L1 | L2 | L_conn]
    expected_L_dense = np.concatenate(
        [L1_dense, L2_dense, L_conn_dense], axis=1
    )

    merged = IncrementalRREFBitslice.merge(
        bs1, bs2,
        connecting_edges=[e.copy() for e in connecting_edges],
        connecting_syndromes=(
            None if connecting_syndromes is None else
            [None if s is None else s.copy() for s in connecting_syndromes]
        ),
        L_rows_new=L_rows_new_conn,
    )

    _assert_logical_invariants(
        merged, expected_L_dense,
        label=f"merge frs={free_region_store} nL={n_logical} seed={seed}",
    )


# Standalone script mode

def _run_all_explicit():
    explicit = [
        test_empty_construction,
        test_single_column_single_row,
        test_dependent_column_via_duplicate,
        test_three_columns_xor_relation,
        test_free_region_store_true_batch,
        test_add_column_then_add_columns,
        test_merge_no_connecting_edges,
        test_merge_with_connecting_edge_no_new_rows,
        test_verify_runs_clean_on_random_inputs,
        test_4a_n_logical_zero_is_no_op,
        test_4b_explicit_logical_partition_small,
    ]
    for fn in explicit:
        fn()
        print(f"  [ok] {fn.__name__}")


if __name__ == "__main__":
    print("== Explicit unit tests ==")
    _run_all_explicit()

    print("\n== Hypothesis property tests ==")
    # @given-decorated functions take no arguments.
    test_random_add_columns_sequences()
    print("  [ok] test_random_add_columns_sequences")
    test_random_merge()
    print("  [ok] test_random_merge")
    test_4c_random_L_propagation_and_flips()
    print("  [ok] test_4c_random_L_propagation_and_flips")
    test_4d_merge_preserves_L_and_flips()
    print("  [ok] test_4d_merge_preserves_L_and_flips")

    print("\nAll equivalence checks passed.")
