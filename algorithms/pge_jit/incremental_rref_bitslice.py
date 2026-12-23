"""
incremental_rref_bitslice.py - bitslice GF(2) RREF of the streaming PGE.

Same API as incremental_rref_batch.IncrementalRREFBatch (add_column,
add_columns, is_valid, verify, static merge) with matrices stored column-major
as Python ints, bit i = row i: T_cols / U_cols / H_cols / s / s_prime over
n_checks bits, b bit i = 1 iff row i has no pivot.  With n_logical > 0 it also
keeps L_rows[i] (bit j = L[i, j]) and splits the null-space basis at creation
into Z_logical_errors (+ Z_logical_flips) and Z_stabilizers.  L_rows lives in
fault space and is never touched by row operations.  For n_logical == 0 the
shared fields are bit-identical to IncrementalRREFBatch; null vectors match
as a multiset.
"""

import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# Bit helpers
# ---------------------------------------------------------------------------

def _lowest_set_bit_pos(x: int) -> int:
    """Position of the lowest set bit of x. Returns -1 if x == 0."""
    if x == 0:
        return -1
    return (x & -x).bit_length() - 1


def _iter_set_bits(x: int):
    """Yield bit positions of all set bits in x, in ascending order."""
    while x:
        yield (x & -x).bit_length() - 1
        x &= x - 1


def _int_from_uint8_array(a: np.ndarray) -> int:
    """Convert a 1-D uint8 array to an LSB-first integer (a[i] -> bit i)."""
    out = 0
    for i in range(len(a)):
        if a[i]:
            out |= 1 << i
    return out


def _uint8_array_from_int(x: int, length: int) -> np.ndarray:
    """Convert an LSB-first integer to a 1-D uint8 array of length ``length``."""
    arr = np.zeros(length, dtype=np.uint8)
    i = 0
    v = x
    while v and i < length:
        if v & 1:
            arr[i] = 1
        v >>= 1
        i += 1
    return arr


# ---------------------------------------------------------------------------
# Bitslice incremental RREF
# ---------------------------------------------------------------------------

class IncrementalRREFBitslice:
    """Drop-in equivalent of IncrementalRREFBatch with column-major int storage."""

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self,
                 free_region_store: bool = False,
                 n_logical: int = 0):
        self.free_region_store: bool = free_region_store
        self.n_logical: int = n_logical

        self.n_checks: int = 0
        self.n_bits:   int = 0

        self.T_cols:  list[int] = []   # length n_checks
        self.U_cols:  list[int] = []   # variable; depends on free_region_store
        self.H_cols:  list[int] = []   # length n_bits

        self.pivot_map: list[Optional[int]] = []   # length n_checks

        # With n_logical == 0 every null vector counts as a stabilizer.
        self.L_rows: list[int] = [0] * n_logical    # length n_logical, each n_bits bits

        self.Z_logical_errors: list[int] = []       # null vectors with (L @ z) != 0
        self.Z_stabilizers:    list[int] = []       # null vectors with (L @ z) == 0
        self.Z_logical_flips:  list[int] = []       # parallel to Z_logical_errors

        self.s:       int = 0          # n_checks bits
        self.s_prime: int = 0          # n_checks bits
        self.b:       int = 0          # n_checks bits; bit i = 1 iff pivot_map[i] is None

    # ------------------------------------------------------------------
    # Count properties
    # ------------------------------------------------------------------
    @property
    def n_logical_errors(self) -> int:
        return len(self.Z_logical_errors)

    @property
    def n_stabilizers(self) -> int:
        return len(self.Z_stabilizers)

    @property
    def n_null_basis(self) -> int:
        """Total number of null-space basis vectors (logical + stabilizer)."""
        return len(self.Z_logical_errors) + len(self.Z_stabilizers)

    # ------------------------------------------------------------------
    # Internal: extend by n_new check rows (T becomes [[T, 0], [0, I]];
    # existing columns pad with zero bits)
    # ------------------------------------------------------------------
    def _extend_checks(self, n_new: int, s_extra: np.ndarray) -> None:
        old_n = self.n_checks

        for k in range(n_new):
            self.T_cols.append(1 << (old_n + k))

        s_extra_int = _int_from_uint8_array(s_extra)
        self.s       |= s_extra_int << old_n
        self.s_prime |= s_extra_int << old_n

        self.pivot_map.extend([None] * n_new)
        self.b |= ((1 << n_new) - 1) << old_n

        self.n_checks += n_new

    # ------------------------------------------------------------------
    # Internal: T @ m_col in bitslice form
    # ------------------------------------------------------------------
    def _T_matmul_col(self, m_col: int) -> int:
        """T @ m_col = XOR of T_cols[k] over the set bits k of m_col."""
        result = 0
        m = m_col
        while m:
            k = (m & -m).bit_length() - 1
            result ^= self.T_cols[k]
            m &= m - 1
        return result

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def add_column(self,
                   h: np.ndarray,
                   s_extra: Optional[np.ndarray] = None,
                   L_rows_new: Optional[list[int]] = None,
                   verify: bool = False) -> None:
        """Add a single column (wrapper around add_columns)."""
        self.add_columns([h], s_extra, L_rows_new=L_rows_new, verify=verify)

    def add_columns(self,
                    columns: list[np.ndarray],
                    s_extra: Optional[np.ndarray] = None,
                    L_rows_new: Optional[list[int]] = None,
                    verify: bool = False) -> None:
        """
        Add len(columns) columns at once (IncrementalRREFBatch.add_columns
        contract: columns over the shared check index map, shorter ones
        zero-padded; s_extra = syndrome of the new check rows, required iff
        the longest column exceeds n_checks).  L_rows_new[i] bit j =
        L[i, new fault j]; required iff n_logical > 0.  Each dependent column
        creates one null vector, classified at once by (L_rows @ z) mod 2.
        """
        if not columns:
            return

        n_cols = len(columns)
        columns = [np.asarray(c, dtype=np.uint8) for c in columns]

        max_len = max(len(c) for c in columns)
        assert max_len >= self.n_checks, (
            f"Longest column length {max_len} < current n_checks {self.n_checks}"
        )

        if max_len > self.n_checks:
            n_new = max_len - self.n_checks
            assert s_extra is not None and len(s_extra) == n_new, (
                f"s_extra of length {n_new} required for {n_new} new check rows"
            )
            s_extra = np.asarray(s_extra, dtype=np.uint8)
            self._extend_checks(n_new, s_extra)
        else:
            assert s_extra is None, (
                "s_extra must be None when no new check rows are introduced"
            )

        # L_rows_new goes into L_rows before the reduction loop: a dependent
        # column's z must see the new faults' L bits.
        if self.n_logical > 0:
            assert L_rows_new is not None and len(L_rows_new) == self.n_logical, (
                f"L_rows_new of length {self.n_logical} required when n_logical>0"
            )
            for i in range(self.n_logical):
                self.L_rows[i] |= int(L_rows_new[i]) << self.n_bits
        else:
            assert L_rows_new is None, (
                "L_rows_new must be None when n_logical == 0"
            )

        M_cols       = [_int_from_uint8_array(c) for c in columns]
        M_prime_cols = [self._T_matmul_col(m)    for m in M_cols]

        # New column j has fault index n_bits_start + j.
        n_bits_start = self.n_bits

        for j in range(n_cols):
            candidates = self.b & M_prime_cols[j]

            if candidates == 0:
                # Dependent: null vector = new bit + the pivot columns of the set rows.
                z = 1 << (n_bits_start + j)
                m = M_prime_cols[j]
                while m:
                    i = (m & -m).bit_length() - 1
                    z |= 1 << self.pivot_map[i]
                    m &= m - 1

                if self.n_logical > 0:
                    flip = 0
                    for i in range(self.n_logical):
                        if (self.L_rows[i] & z).bit_count() & 1:
                            flip |= 1 << i
                    if flip:
                        self.Z_logical_errors.append(z)
                        self.Z_logical_flips.append(flip)
                    else:
                        self.Z_stabilizers.append(z)
                else:
                    self.Z_stabilizers.append(z)

                if self.free_region_store:
                    self.U_cols.append(M_prime_cols[j])

            else:
                # Independent: lowest pivot-free row; the row operation is a
                # conditional XOR of mask_j per column.
                pivot_row = (candidates & -candidates).bit_length() - 1
                pivot_bit = 1 << pivot_row

                mask_j = M_prime_cols[j] ^ pivot_bit

                for k in range(j + 1, n_cols):
                    if M_prime_cols[k] & pivot_bit:
                        M_prime_cols[k] ^= mask_j

                for c in range(len(self.T_cols)):
                    if self.T_cols[c] & pivot_bit:
                        self.T_cols[c] ^= mask_j
                for c in range(len(self.U_cols)):
                    if self.U_cols[c] & pivot_bit:
                        self.U_cols[c] ^= mask_j

                if self.s_prime & pivot_bit:
                    self.s_prime ^= mask_j

                self.U_cols.append(pivot_bit)

                self.pivot_map[pivot_row] = n_bits_start + j
                self.b ^= pivot_bit

        self.H_cols.extend(M_cols)
        self.n_bits += n_cols

        if verify:
            self.verify()

    def is_valid(self,
                 naive: bool = False,
                 s_naive: Optional[np.ndarray] = None) -> bool:
        """True iff every row with no pivot has s_prime = 0."""
        if naive:
            assert s_naive is not None, "s_naive required when naive=True"
            s_int = _int_from_uint8_array(np.asarray(s_naive, dtype=np.uint8))
            s_prime_check = self._T_matmul_col(s_int)
        else:
            assert s_naive is None, "s_naive must be None when naive=False"
            s_prime_check = self.s_prime

        return (self.b & s_prime_check) == 0

    # ------------------------------------------------------------------
    # Helpers for testing / equivalence checks
    # ------------------------------------------------------------------
    def to_numpy(self) -> dict:
        """Dense numpy view of the state in IncrementalRREFBatch's layout (tests)."""
        n_checks = self.n_checks
        n_bits   = self.n_bits

        def _cols_to_matrix(cols: list[int], n_rows: int) -> np.ndarray:
            mat = np.zeros((n_rows, len(cols)), dtype=np.uint8)
            for k, col in enumerate(cols):
                v = col
                i = 0
                while v and i < n_rows:
                    if v & 1:
                        mat[i, k] = 1
                    v >>= 1
                    i += 1
            return mat

        T = _cols_to_matrix(self.T_cols, n_checks)
        U = _cols_to_matrix(self.U_cols, n_checks)
        H = _cols_to_matrix(self.H_cols, n_checks)
        s        = _uint8_array_from_int(self.s,        n_checks)
        s_prime  = _uint8_array_from_int(self.s_prime,  n_checks)

        Z_logical_errors = [_uint8_array_from_int(z, n_bits)
                            for z in self.Z_logical_errors]
        Z_stabilizers    = [_uint8_array_from_int(z, n_bits)
                            for z in self.Z_stabilizers]
        Z_logical_flips  = [_uint8_array_from_int(f, self.n_logical)
                            for f in self.Z_logical_flips]

        L_dense = np.zeros((self.n_logical, n_bits), dtype=np.uint8)
        for i, row in enumerate(self.L_rows):
            v = row
            j = 0
            while v and j < n_bits:
                if v & 1:
                    L_dense[i, j] = 1
                v >>= 1
                j += 1

        # Combined Z for comparisons with the non-JIT class (compare as a multiset).
        Z_combined = Z_logical_errors + Z_stabilizers

        return dict(
            T=T, U=U, H=H,
            s=s, s_prime=s_prime,
            Z=Z_combined,
            Z_logical_errors=Z_logical_errors,
            Z_stabilizers=Z_stabilizers,
            Z_logical_flips=Z_logical_flips,
            L=L_dense,
            pivot_map=list(self.pivot_map),
            n_checks=n_checks, n_bits=n_bits,
            n_logical=self.n_logical,
            free_region_store=self.free_region_store,
        )

    def verify(self) -> None:
        """Assert the RREF invariants on dense views (T s = s', T H structure,
        H z = 0 and the flip of every null vector, rank-nullity, b); tests only."""
        st = self.to_numpy()
        T, U, H = st['T'], st['U'], st['H']
        s, s_prime = st['s'], st['s_prime']
        Z_le   = st['Z_logical_errors']
        Z_st   = st['Z_stabilizers']
        Z_flips = st['Z_logical_flips']
        L_dense = st['L']

        if self.n_checks == 0:
            return

        if self.n_bits > 0:
            TH = (T @ H) % 2
        else:
            TH = np.zeros((self.n_checks, 0), dtype=np.uint8)

        if len(s) > 0:
            assert np.array_equal((T @ s) % 2, s_prime), \
                "Invariant violated: T @ s != s_prime"

        if self.free_region_store:
            assert np.array_equal(TH, U), \
                "Invariant violated: T @ H != U (free_region_store=True)"
        else:
            for i in range(self.n_checks):
                if self.pivot_map[i] is not None:
                    j = self.pivot_map[i]
                    expected = np.zeros(self.n_checks, dtype=np.uint8)
                    expected[i] = 1
                    assert np.array_equal(TH[:, j], expected), \
                        f"Invariant violated: T @ H pivot col {j} != e_{i}"
            pivot_cols = set(p for p in self.pivot_map if p is not None)
            for j in range(self.n_bits):
                if j not in pivot_cols:
                    for i in range(self.n_checks):
                        if self.pivot_map[i] is None:
                            assert TH[i, j] == 0, (
                                f"Invariant violated: free col {j} has 1 "
                                f"at zero row {i} of T @ H"
                            )

        for k, z in enumerate(Z_le):
            assert np.array_equal(
                (H @ z) % 2, np.zeros(self.n_checks, dtype=np.uint8)
            ), f"Invariant violated: logical-error null vector {k} fails H @ z == 0"
        for k, z in enumerate(Z_st):
            assert np.array_equal(
                (H @ z) % 2, np.zeros(self.n_checks, dtype=np.uint8)
            ), f"Invariant violated: stabilizer null vector {k} fails H @ z == 0"

        if self.n_logical > 0:
            zero_flip = np.zeros(self.n_logical, dtype=np.uint8)
            for k, (z, flip) in enumerate(zip(Z_le, Z_flips)):
                expected_flip = (L_dense @ z) % 2
                assert np.array_equal(flip, expected_flip), (
                    f"Invariant violated: Z_logical_flips[{k}]={flip.tolist()} "
                    f"!= (L @ z) % 2 = {expected_flip.tolist()}"
                )
                assert not np.array_equal(expected_flip, zero_flip), (
                    f"Invariant violated: Z_logical_errors[{k}] has zero flip"
                )
            for k, z in enumerate(Z_st):
                lhs = (L_dense @ z) % 2
                assert np.array_equal(lhs, zero_flip), (
                    f"Invariant violated: Z_stabilizers[{k}] has nonzero flip "
                    f"{lhs.tolist()}"
                )

        n_pivots = sum(1 for p in self.pivot_map if p is not None)
        n_null   = len(Z_le) + len(Z_st)
        assert n_pivots + n_null == self.n_bits, (
            f"Invariant violated: rank-nullity "
            f"(n_pivots={n_pivots}, |Z|={n_null}, n_bits={self.n_bits})"
        )

        for i in range(self.n_checks):
            bit = (self.b >> i) & 1
            should_be_set = (self.pivot_map[i] is None)
            assert bool(bit) == should_be_set, (
                f"Invariant violated: b bit {i}={bit} but pivot_map[{i}]="
                f"{self.pivot_map[i]}"
            )

    @staticmethod
    def merge(c1: 'IncrementalRREFBitslice',
              c2: 'IncrementalRREFBitslice',
              connecting_edges: list[np.ndarray],
              connecting_syndromes: Optional[list[Optional[np.ndarray]]] = None,
              L_rows_new: Optional[list[int]] = None,
              verify: bool = False) -> 'IncrementalRREFBitslice':
        """
        Block-diagonal merge (semantics of IncrementalRREFBatch.merge): c2's
        rows shift by c1.n_checks, its fault indices (pivot_map, Z, L_rows) by
        c1.n_bits, flips concatenate unchanged; then the connecting edges go
        through add_columns with L_rows_new (required iff n_logical > 0).
        """
        assert c1.free_region_store == c2.free_region_store, (
            "Cannot merge clusters with different free_region_store strategies"
        )
        assert c1.n_logical == c2.n_logical, (
            f"Cannot merge clusters with different n_logical "
            f"({c1.n_logical} vs {c2.n_logical})"
        )

        merged = IncrementalRREFBitslice(
            free_region_store=c1.free_region_store,
            n_logical=c1.n_logical,
        )
        n1_checks, n2_checks = c1.n_checks, c2.n_checks
        n1_bits,   n2_bits   = c1.n_bits,   c2.n_bits
        merged.n_checks = n1_checks + n2_checks
        merged.n_bits   = n1_bits   + n2_bits

        merged.T_cols = list(c1.T_cols) + [col << n1_checks for col in c2.T_cols]

        merged.U_cols = list(c1.U_cols) + [col << n1_checks for col in c2.U_cols]

        merged.H_cols = list(c1.H_cols) + [col << n1_checks for col in c2.H_cols]

        merged.pivot_map = list(c1.pivot_map) + [
            (p + n1_bits if p is not None else None) for p in c2.pivot_map
        ]

        merged.Z_logical_errors = (
            list(c1.Z_logical_errors)
            + [z << n1_bits for z in c2.Z_logical_errors]
        )
        merged.Z_stabilizers = (
            list(c1.Z_stabilizers)
            + [z << n1_bits for z in c2.Z_stabilizers]
        )
        merged.Z_logical_flips = (
            list(c1.Z_logical_flips) + list(c2.Z_logical_flips)
        )

        if c1.n_logical > 0:
            merged.L_rows = [
                c1.L_rows[i] | (c2.L_rows[i] << n1_bits)
                for i in range(c1.n_logical)
            ]

        merged.s       = c1.s       | (c2.s       << n1_checks)
        merged.s_prime = c1.s_prime | (c2.s_prime << n1_checks)
        merged.b       = c1.b       | (c2.b       << n1_checks)

        if connecting_edges:
            if connecting_syndromes is None:
                connecting_syndromes = [None] * len(connecting_edges)
            assert len(connecting_syndromes) == len(connecting_edges), (
                "connecting_syndromes length must match connecting_edges"
            )
            s_extra_parts = [
                np.asarray(s, dtype=np.uint8)
                for s in connecting_syndromes
                if s is not None
            ]
            s_extra_combined = (
                np.concatenate(s_extra_parts) if s_extra_parts else None
            )
            merged.add_columns(
                connecting_edges, s_extra_combined, L_rows_new=L_rows_new,
            )
        else:
            assert L_rows_new is None, (
                "L_rows_new must be None when there are no connecting edges"
            )

        if verify:
            merged.verify()

        return merged
