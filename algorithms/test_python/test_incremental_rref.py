"""
test_incremental_rref.py - property tests for the dense IncrementalRREF.

Hypothesis draws small GF(2) matrices; verify() runs after every insert.
Layers: add_column (same-check, new-check, mixed), is_valid incremental vs
naive, merge (block-diagonal, connecting edges, rank sums), hand-built codes,
column-order independence, and the _gf2_rank helper.
"""

import numpy as np
import pytest
from hypothesis import given, settings, assume
import hypothesis.strategies as st

from incremental_rref import IncrementalRREF, _gf2_rank


def build_single_cluster(H: np.ndarray, s: np.ndarray, frs: bool = False) -> IncrementalRREF:
    """Add every column of H in order; the first carries s_extra=s (all check rows at once)."""
    n_checks, n_bits = H.shape
    cluster = IncrementalRREF(free_region_store=frs)
    cluster.add_column(H[:, 0], s_extra=s, verify=True)
    for j in range(1, n_bits):
        cluster.add_column(H[:, j], verify=True)
    return cluster


def _gf2_solve(T: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Solve T @ x = b over GF(2); T square and invertible."""
    n = T.shape[0]
    aug = np.hstack([T.copy(), b.reshape(-1, 1)]).astype(np.uint8)
    for col in range(n):
        pivot = None
        for row in range(col, n):
            if aug[row, col] == 1:
                pivot = row
                break
        assert pivot is not None, "T is singular — cannot solve"
        aug[[col, pivot]] = aug[[pivot, col]]
        for row in range(n):
            if row != col and aug[row, col] == 1:
                aug[row] ^= aug[col]
    return aug[:, n] % 2


@st.composite
def small_gf2_matrix_and_syndrome(draw, max_rows=8, max_cols=8):
    """Draw a uint8 GF(2) matrix H and a syndrome s of matching length."""
    n_rows = draw(st.integers(1, max_rows))
    n_cols = draw(st.integers(1, max_cols))
    H = np.array(
        draw(st.lists(
            st.lists(st.integers(0, 1), min_size=n_cols, max_size=n_cols),
            min_size=n_rows, max_size=n_rows
        )),
        dtype=np.uint8
    )
    s = np.array(
        draw(st.lists(st.integers(0, 1), min_size=n_rows, max_size=n_rows)),
        dtype=np.uint8
    )
    return H, s


@st.composite
def two_gf2_matrices_and_syndromes(draw, max_rows=6, max_cols=6):
    """Draw two independent (H, s) pairs for merge tests."""
    H1, s1 = draw(small_gf2_matrix_and_syndrome(max_rows=max_rows, max_cols=max_cols))
    H2, s2 = draw(small_gf2_matrix_and_syndrome(max_rows=max_rows, max_cols=max_cols))
    return H1, s1, H2, s2


class TestLayer1AddColumn:
    """verify() must pass after every add_column call (both free_region_store modes)."""

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=10))
    @settings(max_examples=200)
    def test_1a_same_check_columns(self, hs):
        """All inserts after the first have len(h) == n_checks."""
        H, s = hs
        n_checks, n_cols = H.shape

        for frs in (False, True):
            cluster = IncrementalRREF(free_region_store=frs)
            cluster.add_column(H[:, 0], s_extra=s, verify=True)
            for j in range(1, n_cols):
                cluster.add_column(H[:, j], verify=True)

    @given(
        n=st.integers(1, 10),
        seed=st.integers(0, 2**31 - 1)
    )
    @settings(max_examples=100)
    def test_1b_block_structure_always_independent(self, n, seed):
        """Every column brings one new check (last entry 1), so the rank grows by 1 each insert."""
        rng = np.random.default_rng(seed)

        for frs in (False, True):
            cluster = IncrementalRREF(free_region_store=frs)
            rank_before = 0

            for j in range(n):
                h = np.zeros(j + 1, dtype=np.uint8)
                h[:j] = rng.integers(0, 2, size=j, dtype=np.uint8)
                h[j] = 1

                s_extra = rng.integers(0, 2, size=1, dtype=np.uint8)
                cluster.add_column(h, s_extra=s_extra, verify=True)

                rank_after = sum(1 for p in cluster.pivot_map if p is not None)
                assert rank_after == rank_before + 1, (
                    f"Rank did not increase at step {j}: "
                    f"before={rank_before}, after={rank_after}"
                )
                rank_before = rank_after

    @given(small_gf2_matrix_and_syndrome(max_rows=6, max_cols=12))
    @settings(max_examples=150)
    def test_1c_mixed_inserts(self, hs):
        """Column j < n_checks brings check j, later columns reuse the rows; rank-nullity at every step."""
        H, s = hs
        n_checks, n_bits = H.shape

        for frs in (False, True):
            cluster = IncrementalRREF(free_region_store=frs)

            for j in range(n_bits):
                if j < n_checks:
                    h = H[:j + 1, j]
                    s_ex = s[j:j + 1]
                    cluster.add_column(h, s_extra=s_ex, verify=True)
                else:
                    cluster.add_column(H[:, j], verify=True)

                n_pivots = sum(1 for p in cluster.pivot_map if p is not None)
                assert n_pivots + len(cluster.Z) == cluster.n_bits, (
                    f"Rank-nullity failed at step {j}: "
                    f"n_pivots={n_pivots}, |Z|={len(cluster.Z)}, n_bits={cluster.n_bits}"
                )


class TestLayer2IsValid:
    """is_valid from the stored s_prime agrees with the naive recompute from s."""

    @given(small_gf2_matrix_and_syndrome(max_rows=7, max_cols=7))
    @settings(max_examples=200)
    def test_2a_valid_syndrome_in_column_space(self, hs):
        """s = H @ e is valid in both modes."""
        H, _ = hs
        n_checks, n_bits = H.shape

        rng = np.random.default_rng(7)
        e = rng.integers(0, 2, size=n_bits, dtype=np.uint8)
        s = (H @ e) % 2

        for frs in (False, True):
            cluster = build_single_cluster(H, s, frs)

            assert cluster.is_valid(naive=False), (
                "is_valid(naive=False) returned False for s = H @ e (s in col(H))"
            )
            assert cluster.is_valid(naive=True, s_naive=s), (
                "is_valid(naive=True) returned False for s = H @ e (s in col(H))"
            )
            assert (
                cluster.is_valid(naive=False)
                == cluster.is_valid(naive=True, s_naive=s)
            ), "naive and incremental is_valid disagree on a valid syndrome"

    @given(small_gf2_matrix_and_syndrome(max_rows=7, max_cols=5))
    @settings(max_examples=200)
    def test_2b_invalid_syndrome_detected(self, hs):
        """s = T^-1 e_i for a zero row i is outside col(H): invalid in both modes."""
        H, _ = hs
        n_checks, n_bits = H.shape

        s_dummy = np.zeros(n_checks, dtype=np.uint8)
        cluster_probe = IncrementalRREF(free_region_store=False)
        cluster_probe.add_column(H[:, 0], s_extra=s_dummy)
        for j in range(1, n_bits):
            cluster_probe.add_column(H[:, j])

        zero_rows = [i for i in range(n_checks) if cluster_probe.pivot_map[i] is None]
        assume(len(zero_rows) > 0)

        zero_row = zero_rows[0]
        target = np.zeros(n_checks, dtype=np.uint8)
        target[zero_row] = 1
        s_invalid = _gf2_solve(cluster_probe.T, target)

        for frs in (False, True):
            cluster = IncrementalRREF(free_region_store=frs)
            cluster.add_column(H[:, 0], s_extra=s_invalid, verify=True)
            for j in range(1, n_bits):
                cluster.add_column(H[:, j], verify=True)

            assert not cluster.is_valid(naive=False), (
                "is_valid(naive=False) returned True for s NOT in col(H)"
            )
            assert not cluster.is_valid(naive=True, s_naive=s_invalid), (
                "is_valid(naive=True) returned True for s NOT in col(H)"
            )
            assert (
                cluster.is_valid(naive=False)
                == cluster.is_valid(naive=True, s_naive=s_invalid)
            ), "naive and incremental is_valid disagree on an invalid syndrome"


class TestLayer3Merge:
    """IncrementalRREF.merge: block-diagonal H, concatenated s / s_prime, rank sum, verify()."""

    @given(two_gf2_matrices_and_syndromes(max_rows=5, max_cols=5))
    @settings(max_examples=150)
    def test_3a_block_diagonal_merge(self, data):
        """No connecting edges: H = [[H1, 0], [0, H2]], s and s_prime concatenate, rank adds."""
        H1, s1, H2, s2 = data
        n1, b1 = H1.shape
        n2, b2 = H2.shape

        for frs in (False, True):
            c1 = build_single_cluster(H1, s1, frs)
            c2 = build_single_cluster(H2, s2, frs)

            merged = IncrementalRREF.merge(c1, c2, connecting_edges=[], verify=True)

            assert merged.n_checks == n1 + n2
            assert merged.n_bits == b1 + b2

            expected_H = np.zeros((n1 + n2, b1 + b2), dtype=np.uint8)
            expected_H[:n1, :b1] = H1
            expected_H[n1:, b1:] = H2
            assert np.array_equal(merged.H, expected_H), (
                "merged.H is not block-diagonal [[H1, 0], [0, H2]]"
            )

            assert np.array_equal(merged.s, np.concatenate([s1, s2]))

            expected_s_prime = np.concatenate([c1.s_prime, c2.s_prime])
            assert np.array_equal(merged.s_prime, expected_s_prime), (
                "merged.s_prime != [s1_prime; s2_prime]"
            )

            rank_c1 =sum(1 for p in c1.pivot_map if p is not None)
            rank_c2 = sum(1 for p in c2.pivot_map if p is not None)
            rank_merged = sum(1 for p in merged.pivot_map if p is not None)
            assert rank_merged == rank_c1 + rank_c2, (
                f"Merged rank {rank_merged} != rank(c1) + rank(c2) = {rank_c1 + rank_c2}"
            )

    @given(
        two_gf2_matrices_and_syndromes(max_rows=4, max_cols=4),
        st.integers(0, 2**31 - 1)
    )
    @settings(max_examples=100)
    def test_3b_connecting_edges(self, data, seed):
        """Random connecting edges over the merged checks: verify() and rank-nullity hold."""
        H1, s1, H2, s2 = data
        n1, b1 = H1.shape
        n2, b2 = H2.shape
        n_total = n1 + n2

        rng = np.random.default_rng(seed)
        n_connecting = rng.integers(0, 5)
        connecting_edges = [
            rng.integers(0, 2, size=n_total, dtype=np.uint8)
            for _ in range(n_connecting)
        ]

        for frs in (False, True):
            c1 = build_single_cluster(H1, s1, frs)
            c2 = build_single_cluster(H2, s2, frs)

            merged = IncrementalRREF.merge(
                c1, c2,
                connecting_edges=connecting_edges,
                verify=True
            )

            n_pivots = sum(1 for p in merged.pivot_map if p is not None)
            assert n_pivots <= n_total

            assert n_pivots + len(merged.Z) == merged.n_bits

    @given(small_gf2_matrix_and_syndrome(max_rows=6, max_cols=8))
    @settings(max_examples=100)
    def test_3c_merge_rank_equals_sum_of_half_ranks(self, hs):
        """Merging the two column halves of H gives rank(c1) + rank(c2) and rank-nullity."""
        H, s = hs
        n_checks, n_bits = H.shape
        assume(n_bits >= 2)

        split = n_bits // 2
        H1 = H[:, :split]
        H2 = H[:, split:]

        s1 = s
        s2 = np.zeros(n_checks, dtype=np.uint8)

        for frs in (False, True):
            c1 = build_single_cluster(H1, s1, frs)
            c2 = build_single_cluster(H2, s2, frs)

            merged = IncrementalRREF.merge(c1, c2, connecting_edges=[], verify=True)

            rank_c1 = sum(1 for p in c1.pivot_map if p is not None)
            rank_c2 = sum(1 for p in c2.pivot_map if p is not None)
            rank_merged = sum(1 for p in merged.pivot_map if p is not None)

            assert rank_merged == rank_c1 + rank_c2, (
                f"Merged rank {rank_merged} != rank(c1)+rank(c2)={rank_c1+rank_c2}"
            )
            assert rank_merged + len(merged.Z) == merged.n_bits


class TestLayer4KnownCodes:
    """Hand-built matrices with known rank, null space and validity."""

    def test_4a_repetition_code(self):
        """3-bit repetition code: rank 2, one null vector, every syndrome valid."""
        H = np.array([[1, 1, 0],
                      [0, 1, 1]], dtype=np.uint8)
        s = np.array([1, 0], dtype=np.uint8)  # H @ [1,0,0]

        for frs in (False, True):
            cluster = build_single_cluster(H, s, frs)

            n_pivots = sum(1 for p in cluster.pivot_map if p is not None)
            assert n_pivots == 2, f"Expected rank 2, got {n_pivots}"
            assert len(cluster.Z) == 1, f"Expected 1 null vector, got {len(cluster.Z)}"

            z = cluster.Z[0]
            assert np.array_equal((H @ z) % 2, np.zeros(2, dtype=np.uint8)), (
                f"Null vector {z} does not satisfy H @ z = 0"
            )

            assert cluster.is_valid(naive=False)
            assert cluster.is_valid(naive=True, s_naive=s)

    def test_4b_full_rank_pcm(self):
        """Full-rank 3x3 H: 3 pivots, empty null space, every syndrome valid."""
        H = np.array([[1, 1, 1],
                      [1, 0, 0],
                      [0, 1, 0]], dtype=np.uint8)
        assert _gf2_rank(H) == 3, "Test matrix must have GF(2) rank 3"
        s = np.array([1, 0, 1], dtype=np.uint8)

        for frs in (False, True):
            cluster = build_single_cluster(H, s, frs)

            n_pivots = sum(1 for p in cluster.pivot_map if p is not None)
            assert n_pivots == 3, f"Expected full rank 3, got {n_pivots}"
            assert len(cluster.Z) == 0, f"Expected empty null space, got {len(cluster.Z)}"

            assert cluster.is_valid(naive=False)
            assert cluster.is_valid(naive=True, s_naive=s)

    def test_4c_rank_deficient_invalid_syndrome(self):
        """H = [[1,0],[0,1],[1,1]] (rank 2 of 3): [1,0,0] invalid, [1,0,1] = H @ [1,0] valid."""
        H = np.array([[1, 0],
                      [0, 1],
                      [1, 1]], dtype=np.uint8)
        s_invalid = np.array([1, 0, 0], dtype=np.uint8)
        s_valid   = np.array([1, 0, 1], dtype=np.uint8)

        for frs in (False, True):
            cluster_inv = IncrementalRREF(free_region_store=frs)
            cluster_inv.add_column(H[:, 0], s_extra=s_invalid, verify=True)
            cluster_inv.add_column(H[:, 1], verify=True)
            assert not cluster_inv.is_valid(naive=False), (
                "Expected invalid syndrome [1,0,0] to be rejected"
            )
            assert not cluster_inv.is_valid(naive=True, s_naive=s_invalid)

            cluster_val =IncrementalRREF(free_region_store=frs)
            cluster_val.add_column(H[:, 0], s_extra=s_valid, verify=True)
            cluster_val.add_column(H[:, 1], verify=True)
            assert cluster_val.is_valid(naive=False), (
                "Expected valid syndrome [1,0,1] to be accepted"
            )
            assert cluster_val.is_valid(naive=True, s_naive=s_valid)

    def test_4d_merge_repetition_codes(self):
        """Two repetition-code clusters merged without edges: rank 4, two null vectors."""
        H = np.array([[1, 1, 0],
                      [0, 1, 1]], dtype=np.uint8)
        s1 = np.array([1, 0], dtype=np.uint8)
        s2 = np.array([0, 1], dtype=np.uint8)

        for frs in (False, True):
            c1 = build_single_cluster(H, s1, frs)
            c2 = build_single_cluster(H, s2, frs)

            merged = IncrementalRREF.merge(c1, c2, connecting_edges=[], verify=True)

            n_pivots = sum(1 for p in merged.pivot_map if p is not None)
            assert n_pivots == 4, f"Expected rank 4, got {n_pivots}"
            assert len(merged.Z) == 2, f"Expected 2 null vectors, got {len(merged.Z)}"

            for k, z in enumerate(merged.Z):
                assert np.array_equal((merged.H @ z) % 2, np.zeros(4, dtype=np.uint8)), (
                    f"Null vector {k} of merged cluster violates H @ z = 0"
                )


class TestLayer5ColumnOrderAndClustering:
    """Order-independent properties and agreement with _gf2_rank."""

    @given(
        small_gf2_matrix_and_syndrome(max_rows=6, max_cols=8),
        st.integers(0, 2**31 - 1)
    )
    @settings(max_examples=150)
    def test_5a_column_order_independence(self, hs, seed):
        """Permuting the insertion order changes neither rank nor |Z|."""
        H, s = hs
        n_checks, n_bits = H.shape

        rng = np.random.default_rng(seed)
        perm = rng.permutation(n_bits)

        for frs in (False, True):
            c_orig = IncrementalRREF(free_region_store=frs)
            c_orig.add_column(H[:, 0], s_extra=s, verify=True)
            for j in range(1, n_bits):
                c_orig.add_column(H[:, j], verify=True)

            c_perm = IncrementalRREF(free_region_store=frs)
            c_perm.add_column(H[:, perm[0]], s_extra=s, verify=True)
            for k in range(1, n_bits):
                c_perm.add_column(H[:, perm[k]], verify=True)

            rank_orig = sum(1 for p in c_orig.pivot_map if p is not None)
            rank_perm = sum(1 for p in c_perm.pivot_map if p is not None)

            assert rank_orig == rank_perm, (
                f"Rank changed with column permutation: orig={rank_orig}, perm={rank_perm}"
            )
            assert len(c_orig.Z) == len(c_perm.Z), (
                f"|Z| changed with column permutation: orig={len(c_orig.Z)}, perm={len(c_perm.Z)}"
            )

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=10))
    @settings(max_examples=200)
    def test_5b_all_intermediate_states_valid(self, hs):
        """verify() and rank-nullity after every add_column."""
        H, s = hs
        n_checks, n_bits = H.shape

        for frs in (False, True):
            cluster = IncrementalRREF(free_region_store=frs)
            cluster.add_column(H[:, 0], s_extra=s, verify=True)
            for j in range(1, n_bits):
                cluster.add_column(H[:, j], verify=True)
                n_pivots = sum(1 for p in cluster.pivot_map if p is not None)
                assert n_pivots + len(cluster.Z) == cluster.n_bits

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=8))
    @settings(max_examples=200)
    def test_5c_gf2_rank_agrees_with_pivot_count(self, hs):
        """_gf2_rank(H) == pivot count of the incremental build."""
        H, s = hs
        n_checks, n_bits = H.shape

        cluster = IncrementalRREF(free_region_store=False)
        cluster.add_column(H[:, 0], s_extra=s)
        for j in range(1, n_bits):
            cluster.add_column(H[:, j])

        expected_rank = _gf2_rank(H)
        actual_rank = sum(1 for p in cluster.pivot_map if p is not None)
        assert actual_rank == expected_rank, (
            f"_gf2_rank(H)={expected_rank} but IncrementalRREF has {actual_rank} pivots"
        )

    @given(
        small_gf2_matrix_and_syndrome(max_rows=4, max_cols=8),
        st.integers(2, 4)
    )
    @settings(max_examples=80)
    def test_5d_pairwise_merge_rank_is_sum(self, hs, n_pieces):
        """One cluster per column block, merged pairwise: rank = sum of block ranks."""
        H, s = hs
        n_checks, n_bits = H.shape
        assume(n_bits >= n_pieces)

        col_groups = [list(range(i, n_bits, n_pieces)) for i in range(n_pieces)]
        col_groups = [g for g in col_groups if len(g) > 0]

        for frs in (False, True):
            sub_clusters = []
            sub_ranks = []
            s_used = s  # full syndrome on the first block, zeros on the rest
            for k, cols in enumerate(col_groups):
                H_sub = H[:, cols]
                s_sub = s_used if k == 0 else np.zeros(n_checks, dtype=np.uint8)
                c = build_single_cluster(H_sub, s_sub, frs)
                sub_clusters.append(c)
                sub_ranks.append(sum(1 for p in c.pivot_map if p is not None))

            expected_total_rank = sum(sub_ranks)

            merged = sub_clusters[0]
            for k in range(1, len(sub_clusters)):
                merged = IncrementalRREF.merge(
                    merged, sub_clusters[k], connecting_edges=[], verify=True
                )

            actual_rank = sum(1 for p in merged.pivot_map if p is not None)
            assert actual_rank == expected_total_rank, (
                f"Merged rank {actual_rank} != sum of sub-ranks {expected_total_rank}"
            )
            assert actual_rank + len(merged.Z) == merged.n_bits


class TestGF2RankHelper:
    """Sanity checks on _gf2_rank."""

    def test_identity_matrices(self):
        """rank(I_n) == n for n = 1..8."""
        for n in range(1, 9):
            I = np.eye(n, dtype=np.uint8)
            assert _gf2_rank(I) == n, f"rank(I_{n}) should be {n}"

    def test_all_zeros(self):
        """rank(0) == 0 for various sizes."""
        for n in range(1, 8):
            Z = np.zeros((n, n), dtype=np.uint8)
            assert _gf2_rank(Z) == 0

    def test_repetition_code(self):
        """rank([[1,1,0],[0,1,1]]) == 2."""
        H = np.array([[1, 1, 0],
                      [0, 1, 1]], dtype=np.uint8)
        assert _gf2_rank(H) == 2

    def test_repeated_rows_give_rank_1(self):
        """A matrix with all identical rows has rank 1."""
        row = np.array([[1, 0, 1, 1]], dtype=np.uint8)
        M = np.repeat(row, 4, axis=0)
        assert _gf2_rank(M) == 1

    @given(small_gf2_matrix_and_syndrome(max_rows=8, max_cols=8))
    @settings(max_examples=200)
    def test_rank_bounded(self, hs):
        """0 <= rank(H) <= min(n_rows, n_cols)."""
        H, _ = hs
        r = _gf2_rank(H)
        assert 0 <= r <= min(H.shape), (
            f"rank {r} out of bounds for shape {H.shape}"
        )

    @given(small_gf2_matrix_and_syndrome(max_rows=6, max_cols=6))
    @settings(max_examples=100)
    def test_rank_transpose_invariant(self, hs):
        """rank(H) == rank(H^T) over GF(2)."""
        H, _ = hs
        assert _gf2_rank(H) == _gf2_rank(H.T), (
            "rank(H) != rank(H^T)"
        )
