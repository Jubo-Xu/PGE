import numpy as np
from typing import Optional


class IncrementalRREF:
    """
    Incremental GF(2) RREF of a cluster's matrix H_C (dense reference used by
    clustering.py): T @ H = U with T invertible, pivot_map, null basis Z and
    the transformed syndrome s' = T @ s.  A column longer than n_checks brings
    new check rows (always independent); one of length n_checks is tested
    for independence on h' = T @ h.
    """

    def __init__(self, free_region_store: bool = False):
        """
        Empty state.  free_region_store=True keeps every column in U (so
        T @ H == U holds exactly), False keeps only pivot columns; fixed for
        the object's life and required to match in merge.
        """
        self.free_region_store: bool = free_region_store

        self.n_checks: int = 0  # rows (checks)
        self.n_bits: int = 0    # columns (bits)

        # H_C, shape (n_checks, n_bits).
        self.H: np.ndarray = np.zeros((0, 0), dtype=np.uint8)

        # RREF of H_C: all columns or pivot columns only (free_region_store).
        self.U: np.ndarray = np.zeros((0, 0), dtype=np.uint8)

        # Row operations, T @ H = U, shape (n_checks, n_checks).
        self.T: np.ndarray = np.zeros((0, 0), dtype=np.uint8)

        # pivot_map[i] = H column of row i's pivot, None for a zero row.
        self.pivot_map: list[Optional[int]] = []

        # Null-space basis vectors of length n_bits.
        self.Z: list[np.ndarray] = []

        # Syndrome on the cluster's checks and s' = T @ s (kept in step).
        self.s: np.ndarray = np.zeros(0, dtype=np.uint8)

        self.s_prime: np.ndarray = np.zeros(0, dtype=np.uint8)

    def add_column(self,
                   h: np.ndarray,
                   s_extra: Optional[np.ndarray] = None,
                   verify: bool = False) -> None:
        """
        Add one column h (uint8, len >= n_checks; h[n_checks:] are new check
        rows whose syndrome bits come in s_extra, which must be None otherwise)
        and update H, U, T, pivot_map, Z, s, s_prime.  verify=True runs
        self.verify() afterwards.
        """
        h = np.asarray(h, dtype=np.uint8)
        assert len(h) >= self.n_checks, (
            f"Column length {len(h)} is less than current n_checks {self.n_checks}"
        )

        # New check rows: T grows block-diagonally with I, so s and s' both
        # just get s_extra appended.
        if len(h) > self.n_checks:
            n_new = len(h) - self.n_checks
            old_n = self.n_checks
            new_n = old_n + n_new

            assert s_extra is not None and len(s_extra) == n_new, (
                f"s_extra of length {n_new} required when adding {n_new} new checks"
            )
            s_extra = np.asarray(s_extra, dtype=np.uint8)

            T_new = np.zeros((new_n, new_n), dtype=np.uint8)
            if old_n > 0:
                T_new[:old_n, :old_n] = self.T
            T_new[old_n:, old_n:] = np.eye(n_new, dtype=np.uint8)
            self.T = T_new

            U_new = np.zeros((new_n, self.U.shape[1]), dtype=np.uint8)
            if old_n > 0 and self.U.shape[1] > 0:
                U_new[:old_n, :] = self.U
            self.U = U_new

            H_new = np.zeros((new_n, self.n_bits), dtype=np.uint8)
            if old_n > 0 and self.n_bits > 0:
                H_new[:old_n, :] = self.H
            self.H = H_new

            self.s = np.concatenate([self.s, s_extra])
            self.s_prime = np.concatenate([self.s_prime, s_extra])

            self.pivot_map.extend([None] * n_new)
            self.n_checks = new_n

        else:
            assert s_extra is None, (
                "s_extra must be None when no new checks are introduced"
            )

        h_prime = (self.T @ h) % 2

        # Pivot = first unpivoted row with h'[i] = 1; none -> dependent column.
        pivot_row = None
        for i in range(self.n_checks):
            if h_prime[i] == 1 and self.pivot_map[i] is None:
                pivot_row = i
                break

        if pivot_row is None:
            # Dependent: null vector = new bit plus the pivot bits of the rows
            # where h' is 1; T and s' unchanged.
            for k in range(len(self.Z)):
                self.Z[k] = np.append(self.Z[k], 0)

            z = np.zeros(self.n_bits + 1, dtype=np.uint8)
            z[self.n_bits] = 1
            for i in range(self.n_checks):
                if h_prime[i] == 1:
                    z[self.pivot_map[i]] = 1
            self.Z.append(z)

            if self.free_region_store:
                self.U = np.hstack([self.U, h_prime.reshape(-1, 1)])

        else:
            # Independent: clear h' outside the pivot row; the same row
            # operations go onto T, U and s' (s' = T s stays true).
            for j in range(self.n_checks):
                if j != pivot_row and h_prime[j] == 1:
                    self.T[j] ^= self.T[pivot_row]
                    self.U[j] ^= self.U[pivot_row]
                    self.s_prime[j] ^= self.s_prime[pivot_row]

            e_pivot = np.zeros(self.n_checks, dtype=np.uint8)
            e_pivot[pivot_row] = 1
            self.U = np.hstack([self.U, e_pivot.reshape(-1, 1)])

            self.pivot_map[pivot_row] = self.n_bits

            for k in range(len(self.Z)):
                self.Z[k] = np.append(self.Z[k], 0)

        self.H = np.hstack([self.H, h.reshape(-1, 1)])
        self.n_bits += 1

        if verify:
            self.verify()

    def is_valid(self,
                 naive: bool = False,
                 s_naive: Optional[np.ndarray] = None) -> bool:
        """
        True iff the syndrome is in the column space of H_C: s' must be 0 on
        every zero row of U.  Uses the stored s_prime, or T @ s_naive when
        naive=True (s_naive required then, forbidden otherwise).
        """
        if naive:
            assert s_naive is not None, "s_naive required when naive=True"
            s_prime_check = (self.T @ np.asarray(s_naive, dtype=np.uint8)) % 2
        else:
            assert s_naive is None, "s_naive must be None when naive=False"
            s_prime_check = self.s_prime

        for i in range(self.n_checks):
            if self.pivot_map[i] is None and s_prime_check[i] == 1:
                return False
        return True

    def verify(self) -> None:
        """
        Assert the invariants (testing aid): T @ s == s_prime; T @ H == U
        (free_region_store) or pivot columns of T @ H unit vectors and free
        columns zero on zero rows; H @ z == 0 for every z in Z; Z independent;
        rank(H) + len(Z) == n_bits; each pivot column of U is a unit vector.
        """
        if self.n_checks == 0:
            return

        TH = (self.T @ self.H) % 2 if self.n_bits > 0 else np.zeros((self.n_checks, 0), dtype=np.uint8)

        if self.n_checks > 0 and len(self.s) > 0:
            assert np.array_equal((self.T @ self.s) % 2, self.s_prime), (
                "Invariant violated: T @ s != s_prime"
            )

        if self.free_region_store:
            assert np.array_equal(TH, self.U), (
                "Invariant violated: T @ H != U (free_region_store=True)"
            )
        else:
            for i in range(self.n_checks):
                if self.pivot_map[i] is not None:
                    j = self.pivot_map[i]
                    expected = np.zeros(self.n_checks, dtype=np.uint8)
                    expected[i] = 1
                    assert np.array_equal(TH[:, j], expected), (
                        f"Invariant violated: pivot column {j} of T @ H is not e_{i}"
                    )
            pivot_cols = set(p for p in self.pivot_map if p is not None)
            for j in range(self.n_bits):
                if j not in pivot_cols:
                    for i in range(self.n_checks):
                        if self.pivot_map[i] is None:
                            assert TH[i, j] == 0, (
                                f"Invariant violated: free column {j} has 1 at zero row {i} of T @ H"
                            )

        for k, z in enumerate(self.Z):
            assert np.array_equal((self.H @ z) % 2, np.zeros(self.n_checks, dtype=np.uint8)), (
                f"Invariant violated: null vector {k} does not satisfy H @ z == 0"
            )

        if len(self.Z) > 1:
            Z_mat = np.array(self.Z, dtype=np.uint8)
            rank_Z = _gf2_rank(Z_mat)
            assert rank_Z == len(self.Z), (
                f"Invariant violated: Z vectors are not linearly independent "
                f"(rank={rank_Z}, len={len(self.Z)})"
            )

        n_pivots = sum(1 for p in self.pivot_map if p is not None)
        assert n_pivots + len(self.Z) == self.n_bits, (
            f"Invariant violated: rank-nullity failed "
            f"(n_pivots={n_pivots}, |Z|={len(self.Z)}, n_bits={self.n_bits})"
        )

        # pivot_map holds H column indices; without free_region_store the U
        # column of a pivot is its rank among the pivots in H column order.
        if self.free_region_store:
            for i in range(self.n_checks):
                if self.pivot_map[i] is not None:
                    j = self.pivot_map[i]
                    assert self.U[i, j] == 1, (
                        f"Invariant violated: U[{i}, {j}] != 1 for pivot_map[{i}]={j}"
                    )
                    for i2 in range(self.n_checks):
                        if i2 != i:
                            assert self.U[i2, j] == 0, (
                                f"Invariant violated: pivot column {j} has 1 at non-pivot row {i2}"
                            )
        else:
            pivot_rows_sorted = sorted(
                (self.pivot_map[i], i)
                for i in range(self.n_checks)
                if self.pivot_map[i] is not None
            )
            for u_col, (j_H, row_i) in enumerate(pivot_rows_sorted):
                assert self.U[row_i, u_col] == 1, (
                    f"Invariant violated: U[{row_i}, {u_col}] != 1 "
                    f"for pivot at H col {j_H}"
                )
                for i2 in range(self.n_checks):
                    if i2 != row_i:
                        assert self.U[i2, u_col] == 0, (
                            f"Invariant violated: U col {u_col} (H col {j_H}) "
                            f"has 1 at non-pivot row {i2}"
                        )

    @staticmethod
    def merge(c1: "IncrementalRREF",
              c2: "IncrementalRREF",
              connecting_edges: list[np.ndarray],
              connecting_syndromes: Optional[list[Optional[np.ndarray]]] = None,
              verify: bool = False) -> "IncrementalRREF":
        """
        New IncrementalRREF for the union of c1 and c2 (disjoint checks and
        bits, c1's rows / bits first): block-diagonal T, U, H, concatenated
        s and s', c2's pivot columns and null vectors shifted by c1.n_bits;
        then each connecting edge (length >= c1.n_checks + c2.n_checks, with
        its s_extra from connecting_syndromes, None = no new checks) is added
        with add_column.  Both inputs must share free_region_store.
        """
        assert c1.free_region_store == c2.free_region_store, (
            "Cannot merge clusters with different free_region_store strategies"
        )
        merged = IncrementalRREF(free_region_store=c1.free_region_store)

        n1_checks = c1.n_checks
        n2_checks = c2.n_checks
        n1_bits = c1.n_bits
        n2_bits = c2.n_bits
        merged.n_checks = n1_checks + n2_checks
        merged.n_bits = n1_bits + n2_bits

        merged.T = np.zeros((merged.n_checks, merged.n_checks), dtype=np.uint8)
        merged.T[:n1_checks, :n1_checks] = c1.T
        merged.T[n1_checks:, n1_checks:] = c2.T

        # U is indexed by its own column count (differs from n_bits without
        # free_region_store); pivot_map and Z are indexed by H columns.
        u1_cols = c1.U.shape[1]
        u2_cols = c2.U.shape[1]
        merged.U = np.zeros((merged.n_checks, u1_cols + u2_cols), dtype=np.uint8)
        merged.U[:n1_checks, :u1_cols] = c1.U
        merged.U[n1_checks:, u1_cols:] = c2.U

        merged.H = np.zeros((merged.n_checks, merged.n_bits), dtype=np.uint8)
        merged.H[:n1_checks, :n1_bits] = c1.H
        merged.H[n1_checks:, n1_bits:] = c2.H

        pivot_map_c2_shifted = [
            (p + n1_bits if p is not None else None)
            for p in c2.pivot_map
        ]
        merged.pivot_map = list(c1.pivot_map) + pivot_map_c2_shifted

        merged.Z = []
        for z in c1.Z:
            merged.Z.append(np.concatenate([z, np.zeros(n2_bits, dtype=np.uint8)]))
        for z in c2.Z:
            merged.Z.append(np.concatenate([np.zeros(n1_bits, dtype=np.uint8), z]))

        merged.s = np.concatenate([c1.s, c2.s])
        merged.s_prime = np.concatenate([c1.s_prime, c2.s_prime])

        if connecting_syndromes is None:
            connecting_syndromes = [None] * len(connecting_edges)
        assert len(connecting_syndromes) == len(connecting_edges)

        for h, s_ex in zip(connecting_edges, connecting_syndromes):
            merged.add_column(np.asarray(h, dtype=np.uint8), s_ex)

        if verify:
            merged.verify()

        return merged


def _gf2_rank(M: np.ndarray) -> int:
    """Rank of a GF(2) matrix by row reduction."""
    M = M.copy() % 2
    rank = 0
    for col in range(M.shape[1]):
        pivot = None
        for row in range(rank, M.shape[0]):
            if M[row, col] == 1:
                pivot = row
                break
        if pivot is None:
            continue
        M[[rank, pivot]] = M[[pivot, rank]]
        for row in range(M.shape[0]):
            if row != rank and M[row, col] == 1:
                M[row] ^= M[rank]
        rank += 1
    return rank
