"""
test_incremental_rref_batch.py - property tests for IncrementalRREFBatch.

Reference: IncrementalRREF (test_incremental_rref.py).  Section 1 repeats its
layers with single-element add_columns calls, Section 2 covers k > 1 columns
per call (full batch, random grouping, null space, block-diagonal case, batch
merge, varying column lengths).  Every state must be field-identical to the
sequential build (T, U, H, s, s_prime, pivot_map, Z).
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from incremental_rref import IncrementalRREF, _gf2_rank
from incremental_rref_batch import IncrementalRREFBatch


def build_single_cluster(H: np.ndarray, s: np.ndarray,
                          frs: bool = False) -> IncrementalRREF:
    """Sequential reference: all columns of H one by one, column 0 with s_extra=s."""
    cluster = IncrementalRREF(free_region_store=frs)
    cluster.add_column(H[:, 0], s_extra=s)
    for j in range(1, H.shape[1]):
        cluster.add_column(H[:, j])
    return cluster


def build_single_cluster_batch(H: np.ndarray, s: np.ndarray,
                                frs: bool = False) -> IncrementalRREFBatch:
    """Same build through single-element add_columns calls."""
    cluster = IncrementalRREFBatch(free_region_store=frs)
    cluster.add_columns([H[:, 0]], s_extra=s)
    for j in range(1, H.shape[1]):
        cluster.add_columns([H[:, j]])
    return cluster


def _assert_fields_equal(batch_c, ref_c, label: str = '') -> None:
    """Batch state == reference state in every field (Z same vectors, same order)."""
    tag = f" [{label}]" if label else ""
    assert batch_c.n_checks == ref_c.n_checks,   f"n_checks mismatch{tag}"
    assert batch_c.n_bits   == ref_c.n_bits,     f"n_bits mismatch{tag}"
    assert np.array_equal(batch_c.H,       ref_c.H),       f"H mismatch{tag}"
    assert np.array_equal(batch_c.T,       ref_c.T),       f"T mismatch{tag}"
    assert np.array_equal(batch_c.U,       ref_c.U),       f"U mismatch{tag}"
    assert np.array_equal(batch_c.s,       ref_c.s),       f"s mismatch{tag}"
    assert np.array_equal(batch_c.s_prime, ref_c.s_prime), f"s_prime mismatch{tag}"
    assert batch_c.pivot_map == ref_c.pivot_map,           f"pivot_map mismatch{tag}"
    assert len(batch_c.Z) == len(ref_c.Z),                 f"|Z| mismatch{tag}"
    for k, (zb, zr) in enumerate(zip(batch_c.Z, ref_c.Z)):
        assert np.array_equal(zb, zr), f"Z[{k}] mismatch{tag}"


def _assert_invariants(c, label: str = '') -> None:
    """verify(), rank-nullity and H @ z == 0 for every null vector."""
    c.verify()
    n_pivots = sum(1 for p in c.pivot_map if p is not None)
    tag = f" [{label}]" if label else ""
    assert n_pivots + len(c.Z) == c.n_bits, f"rank-nullity{tag}"
    for k, z in enumerate(c.Z):
        assert np.array_equal(
            (c.H @ z) % 2, np.zeros(c.n_checks, dtype=np.uint8)
        ), f"null vector {k} violates H @ z == 0{tag}"


@st.composite
def small_gf2_matrix_and_syndrome(draw, max_rows=8, max_cols=8):
    n_rows = draw(st.integers(1, max_rows))
    n_cols = draw(st.integers(1, max_cols))
    H = np.array(
        draw(st.lists(
            st.lists(st.integers(0, 1), min_size=n_cols, max_size=n_cols),
            min_size=n_rows, max_size=n_rows,
        )),
        dtype=np.uint8,
    )
    s = np.array(
        draw(st.lists(st.integers(0, 1), min_size=n_rows, max_size=n_rows)),
        dtype=np.uint8,
    )
    return H, s


@st.composite
def two_gf2_matrices_and_syndromes(draw, max_rows=6, max_cols=6):
    H1, s1 = draw(small_gf2_matrix_and_syndrome(max_rows=max_rows, max_cols=max_cols))
    H2, s2 = draw(small_gf2_matrix_and_syndrome(max_rows=max_rows, max_cols=max_cols))
    return H1, s1, H2, s2


class TestSection1_S1a_SameCheckColumns:
    """Layer 1a: same-check columns, field-identical after every insert."""

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=10))
    @settings(max_examples=200)
    def test_s1a_field_identical_after_each_insert(self, hs):
        H, s = hs
        for frs in (False, True):
            ref   = IncrementalRREF(free_region_store=frs)
            batch = IncrementalRREFBatch(free_region_store=frs)

            ref.add_column(H[:, 0], s_extra=s, verify=True)
            batch.add_columns([H[:, 0]], s_extra=s, verify=True)
            _assert_fields_equal(batch, ref, label=f"frs={frs} col=0")

            for j in range(1, H.shape[1]):
                ref.add_column(H[:, j], verify=True)
                batch.add_columns([H[:, j]], verify=True)
                _assert_fields_equal(batch, ref, label=f"frs={frs} col={j}")


class TestSection1_S1b_BlockStructure:
    """Layer 1b: one new check row per column, field-identical, rank grows by 1."""

    @given(
        n=st.integers(1, 10),
        seed=st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=100)
    def test_s1b_block_structure_field_identical(self, n, seed):
        rng = np.random.default_rng(seed)
        for frs in (False, True):
            ref   = IncrementalRREF(free_region_store=frs)
            batch = IncrementalRREFBatch(free_region_store=frs)
            rank_before = 0

            for j in range(n):
                h       = np.zeros(j + 1, dtype=np.uint8)
                h[:j]   = rng.integers(0, 2, size=j, dtype=np.uint8)
                h[j]    = 1
                s_extra = rng.integers(0, 2, size=1, dtype=np.uint8)

                ref.add_column(h, s_extra=s_extra, verify=True)
                batch.add_columns([h.copy()], s_extra=s_extra.copy(), verify=True)
                _assert_fields_equal(batch, ref, label=f"frs={frs} step={j}")

                rank_after = sum(1 for p in batch.pivot_map if p is not None)
                assert rank_after == rank_before + 1, (
                    f"Rank did not grow at step {j}: before={rank_before}, after={rank_after}"
                )
                rank_before = rank_after


class TestSection1_S1c_MixedInserts:
    """Layer 1c: mixed inserts, field-identical, rank-nullity at every step."""

    @given(small_gf2_matrix_and_syndrome(max_rows=6, max_cols=12))
    @settings(max_examples=150)
    def test_s1c_mixed_inserts_field_identical(self, hs):
        H, s = hs
        n_checks, n_bits = H.shape
        for frs in (False, True):
            ref   = IncrementalRREF(free_region_store=frs)
            batch = IncrementalRREFBatch(free_region_store=frs)

            for j in range(n_bits):
                if j < n_checks:
                    h, s_ex = H[:j + 1, j], s[j:j + 1]
                else:
                    h, s_ex = H[:, j], None

                ref.add_column(h, s_extra=s_ex)
                batch.add_columns(
                    [h.copy()],
                    s_extra=(s_ex.copy() if s_ex is not None else None),
                )
                _assert_fields_equal(batch, ref, label=f"frs={frs} col={j}")

                n_pivots = sum(1 for p in batch.pivot_map if p is not None)
                assert n_pivots + len(batch.Z) == batch.n_bits


class TestSection1_S2_IsValid:
    """Layer 2: is_valid agrees with the sequential build."""

    @given(small_gf2_matrix_and_syndrome(max_rows=7, max_cols=7))
    @settings(max_examples=200)
    def test_s2_valid_syndrome(self, hs):
        """s = H @ e: both valid."""
        H, _ = hs
        n_bits = H.shape[1]
        rng = np.random.default_rng(42)
        e = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        s = (H @ e) % 2

        for frs in (False, True):
            ref   = build_single_cluster(H, s, frs)
            batch = build_single_cluster_batch(H, s, frs)
            _assert_fields_equal(batch, ref)
            assert batch.is_valid(naive=False) == ref.is_valid(naive=False)
            assert batch.is_valid(naive=True, s_naive=s) == ref.is_valid(naive=True, s_naive=s)
            assert batch.is_valid(naive=False)

    @given(small_gf2_matrix_and_syndrome(max_rows=7, max_cols=5))
    @settings(max_examples=200)
    def test_s2_invalid_syndrome(self, hs):
        """Syndrome outside col(H): both invalid."""
        H, _ = hs
        n_checks, n_bits = H.shape

        probe = IncrementalRREF()
        probe.add_column(H[:, 0], s_extra=np.zeros(n_checks, dtype=np.uint8))
        for j in range(1, n_bits):
            probe.add_column(H[:, j])

        zero_rows = [i for i in range(n_checks) if probe.pivot_map[i] is None]
        assume(len(zero_rows) > 0)

        def _gf2_solve(T, b):
            n = T.shape[0]
            aug = np.hstack([T.copy(), b.reshape(-1, 1)]).astype(np.uint8)
            for col in range(n):
                piv = next((r for r in range(col, n) if aug[r, col]), None)
                assert piv is not None, "T singular"
                aug[[col, piv]] = aug[[piv, col]]
                for row in range(n):
                    if row != col and aug[row, col]:
                        aug[row] ^= aug[col]
            return aug[:, n] % 2

        target          = np.zeros(n_checks, dtype=np.uint8)
        target[zero_rows[0]] = 1
        s_invalid       = _gf2_solve(probe.T, target)

        for frs in (False, True):
            ref   = build_single_cluster(H, s_invalid, frs)
            batch = build_single_cluster_batch(H, s_invalid, frs)
            _assert_fields_equal(batch, ref)
            assert batch.is_valid(naive=False) == ref.is_valid(naive=False)
            assert not batch.is_valid(naive=False)


class TestSection1_S3_Merge:
    """Layer 3: IncrementalRREFBatch.merge == IncrementalRREF.merge."""

    @given(two_gf2_matrices_and_syndromes(max_rows=5, max_cols=5))
    @settings(max_examples=150)
    def test_s3_block_diagonal_merge(self, data):
        """No connecting edges."""
        H1, s1, H2, s2 = data
        for frs in (False, True):
            c1  = build_single_cluster(H1, s1, frs)
            c2  = build_single_cluster(H2, s2, frs)
            ref = IncrementalRREF.merge(c1, c2, connecting_edges=[], verify=True)

            c1b   = build_single_cluster_batch(H1, s1, frs)
            c2b   = build_single_cluster_batch(H2, s2, frs)
            batch = IncrementalRREFBatch.merge(c1b, c2b, connecting_edges=[], verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs}")

    @given(
        two_gf2_matrices_and_syndromes(max_rows=4, max_cols=4),
        st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=100)
    def test_s3_connecting_edges(self, data, seed):
        """Random connecting edges."""
        H1, s1, H2, s2 = data
        n_total = H1.shape[0] + H2.shape[0]
        rng = np.random.default_rng(seed)
        n_ce = int(rng.integers(0, 5))
        connecting_edges = [
            rng.integers(0, 2, size=n_total, dtype=np.uint8)
            for _ in range(n_ce)
        ]
        for frs in (False, True):
            c1  = build_single_cluster(H1, s1, frs)
            c2  = build_single_cluster(H2, s2, frs)
            ref = IncrementalRREF.merge(c1, c2,
                                        connecting_edges=connecting_edges,
                                        verify=True)

            c1b   = build_single_cluster_batch(H1, s1, frs)
            c2b   = build_single_cluster_batch(H2, s2, frs)
            batch = IncrementalRREFBatch.merge(c1b, c2b,
                                               connecting_edges=connecting_edges,
                                               verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs}")


class TestSection1_S4_KnownCodes:
    """Layer 4: hand-built codes, field-identical with exact rank and |Z|."""

    def test_s4_repetition_code(self):
        H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
        s = np.array([1, 0], dtype=np.uint8)
        for frs in (False, True):
            ref   = build_single_cluster(H, s, frs)
            batch = build_single_cluster_batch(H, s, frs)
            _assert_fields_equal(batch, ref)
            assert sum(1 for p in batch.pivot_map if p is not None) == 2
            assert len(batch.Z) == 1
            assert batch.is_valid(naive=False)

    def test_s4_full_rank_pcm(self):
        H = np.array([[1, 1, 1], [1, 0, 0], [0, 1, 0]], dtype=np.uint8)
        assert _gf2_rank(H) == 3
        s = np.array([1, 0, 1], dtype=np.uint8)
        for frs in (False, True):
            ref   = build_single_cluster(H, s, frs)
            batch = build_single_cluster_batch(H, s, frs)
            _assert_fields_equal(batch, ref)
            assert sum(1 for p in batch.pivot_map if p is not None) == 3
            assert len(batch.Z) == 0

    def test_s4_rank_deficient_valid_and_invalid(self):
        H        = np.array([[1, 0], [0, 1], [1, 1]], dtype=np.uint8)
        s_inv    = np.array([1, 0, 0], dtype=np.uint8)
        s_valid  = np.array([1, 0, 1], dtype=np.uint8)
        for frs in (False, True):
            ref_inv   = build_single_cluster(H, s_inv, frs)
            batch_inv = build_single_cluster_batch(H, s_inv, frs)
            _assert_fields_equal(batch_inv, ref_inv)
            assert not batch_inv.is_valid(naive=False)

            ref_val   = build_single_cluster(H, s_valid, frs)
            batch_val = build_single_cluster_batch(H, s_valid, frs)
            _assert_fields_equal(batch_val, ref_val)
            assert batch_val.is_valid(naive=False)

    def test_s4_merge_two_repetition_codes(self):
        H  = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
        s1 = np.array([1, 0], dtype=np.uint8)
        s2 = np.array([0, 1], dtype=np.uint8)
        for frs in (False, True):
            c1  = build_single_cluster(H, s1, frs)
            c2  = build_single_cluster(H, s2, frs)
            ref = IncrementalRREF.merge(c1, c2, connecting_edges=[], verify=True)

            c1b   = build_single_cluster_batch(H, s1, frs)
            c2b   = build_single_cluster_batch(H, s2, frs)
            batch = IncrementalRREFBatch.merge(c1b, c2b, connecting_edges=[], verify=True)
            _assert_fields_equal(batch, ref)

            assert sum(1 for p in batch.pivot_map if p is not None) == 4
            assert len(batch.Z) == 2


class TestSection1_S5_ColumnOrder:
    """Layer 5: column-order independence and _gf2_rank agreement."""

    @given(
        small_gf2_matrix_and_syndrome(max_rows=6, max_cols=8),
        st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=150)
    def test_s5_column_order_independence(self, hs, seed):
        H, s = hs
        n_bits = H.shape[1]
        rng  = np.random.default_rng(seed)
        perm = rng.permutation(n_bits)
        for frs in (False, True):
            orig = build_single_cluster_batch(H, s, frs)
            perm_c = IncrementalRREFBatch(free_region_store=frs)
            perm_c.add_columns([H[:, perm[0]]], s_extra=s)
            for k in range(1, n_bits):
                perm_c.add_columns([H[:, perm[k]]])

            rank_orig = sum(1 for p in orig.pivot_map  if p is not None)
            rank_perm = sum(1 for p in perm_c.pivot_map if p is not None)
            assert rank_orig == rank_perm
            assert len(orig.Z) == len(perm_c.Z)

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=8))
    @settings(max_examples=200)
    def test_s5_gf2_rank_agrees_with_pivot_count(self, hs):
        H, s = hs
        batch = build_single_cluster_batch(H, s)
        expected = _gf2_rank(H)
        actual   = sum(1 for p in batch.pivot_map if p is not None)
        assert actual == expected


class TestSection2_FullBatchEquivalence:
    """2a: one add_columns call with every column == sequential add_column."""

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=10))
    @settings(max_examples=300)
    def test_2a_all_at_once_field_identical(self, hs):
        """Fields identical."""
        H, s = hs
        for frs in (False, True):
            ref   = build_single_cluster(H, s, frs)
            batch = IncrementalRREFBatch(free_region_store=frs)
            batch.add_columns(list(H.T), s_extra=s, verify=True)
            _assert_fields_equal(batch, ref, label=f"frs={frs}")

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=10))
    @settings(max_examples=200)
    def test_2a_is_valid_after_full_batch(self, hs):
        """is_valid agrees in both modes."""
        H, s = hs
        ref   = build_single_cluster(H, s)
        batch = IncrementalRREFBatch()
        batch.add_columns(list(H.T), s_extra=s)
        assert batch.is_valid(naive=False) == ref.is_valid(naive=False)
        assert (batch.is_valid(naive=True, s_naive=s)
                == ref.is_valid(naive=True, s_naive=s))


class TestSection2_RandomBatchGrouping:
    """2b: columns in random contiguous groups, one add_columns call each."""

    @given(
        small_gf2_matrix_and_syndrome(max_rows=8, max_cols=12),
        st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=250)
    def test_2b_random_contiguous_batches_field_identical(self, hs, seed):
        """1..5 contiguous groups of random size; fields identical to sequential."""
        H, s = hs
        n_bits = H.shape[1]
        rng = np.random.default_rng(seed)

        n_groups =int(rng.integers(1, min(n_bits + 1, 6)))
        if n_groups > 1 and n_bits > 1:
            cuts = sorted(rng.choice(range(1, n_bits), size=n_groups - 1,
                                     replace=False).tolist())
        else:
            cuts = []
        boundaries = [0] + cuts + [n_bits]
        groups = [list(range(boundaries[i], boundaries[i + 1]))
                  for i in range(len(boundaries) - 1)
                  if boundaries[i] < boundaries[i + 1]]

        for frs in (False, True):
            ref   = IncrementalRREF(free_region_store=frs)
            first = True
            for g in groups:
                for j in g:
                    ref.add_column(H[:, j], s_extra=(s if first else None))
                    first = False

            batch = IncrementalRREFBatch(free_region_store=frs)
            first = True
            for g in groups:
                cols = [H[:, j] for j in g]
                batch.add_columns(cols, s_extra=(s if first else None), verify=True)
                first = False

            _assert_fields_equal(batch, ref, label=f"frs={frs}")


class TestSection2_NullSpaceCapture:
    """2c: null vectors of a batch with dependent columns."""

    @given(small_gf2_matrix_and_syndrome(max_rows=7, max_cols=9))
    @settings(max_examples=200)
    def test_2c_null_vectors_satisfy_H_z_eq_0(self, hs):
        """Full batch: verify() and H @ z == 0."""
        H, s = hs
        batch = IncrementalRREFBatch()
        batch.add_columns(list(H.T), s_extra=s, verify=True)
        _assert_invariants(batch, label="full-batch")

    def test_2c_explicit_dependent_column_in_batch(self):
        """col2 == col0: rank 2, one null vector, fields identical."""
        H = np.array([[1, 0, 1],
                      [0, 1, 0]], dtype=np.uint8)
        s = np.array([1, 1], dtype=np.uint8)
        ref   = build_single_cluster(H, s)
        batch = IncrementalRREFBatch()
        batch.add_columns(list(H.T), s_extra=s, verify=True)
        _assert_fields_equal(batch, ref)
        assert len(batch.Z) == 1
        z = batch.Z[0]
        assert np.array_equal((H @ z) % 2, np.zeros(2, dtype=np.uint8))

    def test_2c_all_columns_identical_gives_rank_1(self):
        """All columns equal: rank 1, n_bits - 1 null vectors."""
        n_bits = 5
        H = np.ones((3, n_bits), dtype=np.uint8)
        s = np.array([1, 1, 1], dtype=np.uint8)
        batch = IncrementalRREFBatch()
        batch.add_columns(list(H.T), s_extra=s, verify=True)
        n_pivots = sum(1 for p in batch.pivot_map if p is not None)
        assert n_pivots == 1, f"Expected rank 1, got {n_pivots}"
        assert len(batch.Z) == n_bits - 1
        for z in batch.Z:
            assert np.array_equal((H @ z) % 2, np.zeros(3, dtype=np.uint8))

    def test_2c_alternating_independent_dependent(self):
        """Columns 2, 3 repeat 0, 1: rank 2, |Z| = 2, fields identical."""
        H = np.array([[1, 0, 1, 0],
                      [0, 1, 0, 1]], dtype=np.uint8)
        s = np.array([1, 0], dtype=np.uint8)
        ref   = build_single_cluster(H, s)
        batch = IncrementalRREFBatch()
        batch.add_columns(list(H.T), s_extra=s, verify=True)
        _assert_fields_equal(batch, ref)
        assert len(batch.Z) == 2
        for z in batch.Z:
            assert np.array_equal((H @ z) % 2, np.zeros(2, dtype=np.uint8))


class TestSection2_BlockDiagonalOpt:
    """2d: a batch that is zero in every existing check row (block-diagonal shortcut)."""

    @given(
        n_old=st.integers(1, 6),
        n_new=st.integers(1, 6),
        n_cols=st.integers(1, 6),
        seed=st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=150)
    def test_2d_all_new_check_rows_field_identical(self, n_old, n_new, n_cols, seed):
        """Random such batch after n_old rows; fields identical to sequential."""
        rng     = np.random.default_rng(seed)
        n_total = n_old + n_new

        H_init  = rng.integers(0, 2, size=(n_old, n_old), dtype=np.uint8)
        s_init  = rng.integers(0, 2, size=n_old,          dtype=np.uint8)

        H_batch = np.vstack([
            np.zeros((n_old, n_cols), dtype=np.uint8),
            rng.integers(0, 2, size=(n_new, n_cols), dtype=np.uint8),
        ])
        s_extra = rng.integers(0, 2, size=n_new, dtype=np.uint8)

        for frs in (False, True):
            ref = build_single_cluster(H_init, s_init, frs)
            ref.add_column(H_batch[:, 0], s_extra=s_extra)
            for j in range(1, n_cols):
                ref.add_column(H_batch[:, j])

            batch = build_single_cluster_batch(H_init, s_init, frs)
            batch.add_columns(list(H_batch.T), s_extra=s_extra, verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs}")

    def test_2d_explicit_block_diagonal(self):
        """2 existing rows, 3 columns on 2 new rows only."""
        H_init  = np.eye(2, dtype=np.uint8)
        s_init  = np.array([1, 0], dtype=np.uint8)

        H_batch = np.array([
            [0, 0, 0],   # existing rows
            [0, 0, 0],
            [1, 0, 1],   # new rows
            [0, 1, 1],
        ], dtype=np.uint8)
        s_extra = np.array([1, 1], dtype=np.uint8)

        ref = IncrementalRREF()
        ref.add_column(H_init[:, 0], s_extra=s_init)
        ref.add_column(H_init[:, 1])
        ref.add_column(H_batch[:, 0], s_extra=s_extra)
        ref.add_column(H_batch[:, 1])
        ref.add_column(H_batch[:, 2])

        batch = IncrementalRREFBatch()
        batch.add_columns([H_init[:, 0]], s_extra=s_init)
        batch.add_columns([H_init[:, 1]])
        batch.add_columns(list(H_batch.T), s_extra=s_extra, verify=True)

        _assert_fields_equal(batch, ref)


class TestSection2_BatchMerge:
    """2e: batch merge with k > 1 connecting edges == sequential merge."""

    @given(
        two_gf2_matrices_and_syndromes(max_rows=4, max_cols=4),
        st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=150)
    def test_2e_batch_merge_field_identical(self, data, seed):
        """Random k in 0..5."""
        H1, s1, H2, s2 = data
        n_total = H1.shape[0] + H2.shape[0]
        rng     = np.random.default_rng(seed)
        n_ce    = int(rng.integers(0, 6))
        connecting_edges = [
            rng.integers(0, 2, size=n_total, dtype=np.uint8)
            for _ in range(n_ce)
        ]
        for frs in (False, True):
            c1  = build_single_cluster(H1, s1, frs)
            c2  = build_single_cluster(H2, s2, frs)
            ref = IncrementalRREF.merge(c1, c2,
                                        connecting_edges=connecting_edges,
                                        verify=True)

            c1b   = build_single_cluster_batch(H1, s1, frs)
            c2b   = build_single_cluster_batch(H2, s2, frs)
            batch = IncrementalRREFBatch.merge(c1b, c2b,
                                               connecting_edges=connecting_edges,
                                               verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs} k={n_ce}")

    def test_2e_deterministic_three_connecting_edges(self):
        """Two known clusters, 3 explicit edges: n_checks 4, n_bits 8."""
        H1 = np.array([[1, 1, 0],
                       [0, 1, 1]], dtype=np.uint8)
        H2 = np.array([[1, 0],
                       [0, 1]], dtype=np.uint8)
        s1 = np.array([1, 0], dtype=np.uint8)
        s2 = np.array([0, 1], dtype=np.uint8)

        ce = [
            np.array([1, 0, 1, 0], dtype=np.uint8),
            np.array([0, 1, 0, 1], dtype=np.uint8),
            np.array([1, 1, 0, 0], dtype=np.uint8),
        ]
        for frs in (False, True):
            c1  = build_single_cluster(H1, s1, frs)
            c2  = build_single_cluster(H2, s2, frs)
            ref = IncrementalRREF.merge(c1, c2, connecting_edges=ce, verify=True)

            c1b   = build_single_cluster_batch(H1, s1, frs)
            c2b   = build_single_cluster_batch(H2, s2, frs)
            batch = IncrementalRREFBatch.merge(c1b, c2b,
                                               connecting_edges=ce, verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs}")
            assert batch.n_checks == 4
            assert batch.n_bits == 8     # b1=3, b2=2, 3 connecting


class TestSection2_VaryingLengthColumns:
    """2f: columns of different lengths in one call; add_columns zero-pads the shorter ones."""

    @given(
        n_existing=st.integers(1, 5),
        n_new=st.integers(1, 5),
        n_cols=st.integers(2, 6),
        seed=st.integers(0, 2**31 - 1),
    )
    @settings(max_examples=150)
    def test_2f_varying_length_zero_padding_field_identical(self,
                                                             n_existing, n_new,
                                                             n_cols, seed):
        """Lengths in [n_existing, n_existing + n_new], the first column longest; reference pads by hand."""
        rng     = np.random.default_rng(seed)
        n_total = n_existing + n_new

        H_init  = rng.integers(0, 2, size=(n_existing, n_existing), dtype=np.uint8)
        s_init  = rng.integers(0, 2, size=n_existing,               dtype=np.uint8)

        lengths    = rng.integers(n_existing, n_total + 1, size=n_cols).tolist()
        lengths[0] = n_total
        cols_raw   = [
            rng.integers(0, 2, size=int(l), dtype=np.uint8) for l in lengths
        ]
        s_extra = rng.integers(0, 2, size=n_new, dtype=np.uint8)

        for frs in (False, True):
            ref = build_single_cluster(H_init, s_init, frs)
            ref.add_column(cols_raw[0], s_extra=s_extra)
            for j in range(1, n_cols):
                col_padded = np.zeros(n_total, dtype=np.uint8)
                col_padded[:len(cols_raw[j])] = cols_raw[j]
                ref.add_column(col_padded)

            batch = build_single_cluster_batch(H_init, s_init, frs)
            batch.add_columns(cols_raw, s_extra=s_extra, verify=True)

            _assert_fields_equal(batch, ref, label=f"frs={frs}")

    def test_2f_explicit_three_varying_length_columns(self):
        """2 existing rows; columns of length 4, 3, 2 (2 new rows)."""
        H_init  = np.eye(2, dtype=np.uint8)
        s_init  = np.array([1, 0], dtype=np.uint8)

        col0    = np.array([1, 0, 1, 1], dtype=np.uint8)
        col1    = np.array([0, 1, 0],    dtype=np.uint8)
        col2    = np.array([1, 1],       dtype=np.uint8)
        s_extra = np.array([1, 0],       dtype=np.uint8)

        ref = IncrementalRREF()
        ref.add_column(H_init[:, 0], s_extra=s_init)
        ref.add_column(H_init[:, 1])
        ref.add_column(col0, s_extra=s_extra)
        ref.add_column(np.array([0, 1, 0, 0], dtype=np.uint8))   # col1 padded
        ref.add_column(np.array([1, 1, 0, 0], dtype=np.uint8))   # col2 padded

        batch = IncrementalRREFBatch()
        batch.add_columns([H_init[:, 0]], s_extra=s_init)
        batch.add_columns([H_init[:, 1]])
        batch.add_columns([col0, col1, col2], s_extra=s_extra, verify=True)

        _assert_fields_equal(batch, ref)
        assert batch.n_checks == 4
        assert batch.n_bits   == 5     # 2 init + 3 batch
