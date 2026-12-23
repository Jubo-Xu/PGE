"""
incremental_rref_hardware.py - per-cluster GF(2) RREF with the direct prior-weight gap.

Same API as incremental_rref_bitslice.IncrementalRREFBitslice (add_column,
add_columns, is_valid, static merge) but no null vectors: row-aligned state
b_L[l] (bit i = L[l, pivot fault of row i]), pivot_weight[i], and the running
min_gap / min_gap_obs[l] / counters.  Dependent column with m' = T h_j:
flip_l = XOR(b_L[l] & m') ^ L_new[l][j]; if any flips, gap = w_j (+) sum of
pivot_weight over the set bits of m' (the whole null vector, not b_L & m'),
with the saturating add of the QuantConfig.  w_new must already be in the
weight domain; min_gap lives in the gap domain.  shadow=True drives an
IncrementalRREFBitslice twin and cross-checks every operation (tests only).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Ensure same-folder imports work regardless of how this file is invoked.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from incremental_rref_bitslice import (          # type: ignore
    IncrementalRREFBitslice,
    _int_from_uint8_array,
    _uint8_array_from_int,
)
from quantization_hardware import QuantConfig, Number     # type: ignore


class IncrementalRREFHardware:
    """
    Incremental GF(2) RREF with direct prior-weight gap tracking.
    n_logical observables (0: min_gap stays +inf); quant None = float mode;
    shadow = cross-check against an IncrementalRREFBitslice twin (tests only).
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self,
                 n_logical: int = 0,
                 quant: Optional[QuantConfig] = None,
                 shadow: bool = False):
        self.n_logical: int = n_logical
        self.quant: QuantConfig = quant if quant is not None else QuantConfig.float64()

        self.n_checks: int = 0
        self.n_bits:   int = 0

        self.T_cols: list[int] = []      # length n_checks, bit i of T_cols[k] = T[i, k]

        self.s:       int = 0            # n_checks bits
        self.s_prime: int = 0            # n_checks bits
        self.b:       int = 0            # bit i = 1 iff row i has no pivot

        self.b_L: list[int] = [0] * n_logical   # per observable, n_checks bits
        self.pivot_weight: list[Number] = []    # length n_checks, weight domain

        self.min_gap: Number = self.quant.gap_inf
        self.n_logical_errors: int = 0
        self.n_stabilizers:    int = 0
        # Per observable l: null vectors flipping l (one vector counts for each); min == min_gap.
        self.min_gap_obs:          list[Number] = [self.quant.gap_inf] * n_logical
        self.n_logical_errors_obs: list[int]    = [0] * n_logical

        # Shadow twin (tests only).
        if shadow:
            self._shadow: Optional[IncrementalRREFBitslice] = \
                IncrementalRREFBitslice(n_logical=n_logical)
            self._shadow_w: list[Number] = []   # weight per column, weight domain
            self._gap_log: list[Number] = []    # gap of each logical-error event
            self._flip_log: list[int] = []      # flip mask of each logical-error event
        else:
            self._shadow = None
            self._shadow_w = []
            self._gap_log = []
            self._flip_log = []

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------
    @property
    def has_logical_error(self) -> bool:
        return self.n_logical_errors > 0

    @property
    def logical_error_mask(self) -> int:
        """Bit l set iff some logical-error null vector flips observable l (the hardware LE mask)."""
        mask = 0
        for l in range(self.n_logical):
            if self.n_logical_errors_obs[l] > 0:
                mask |= 1 << l
        return mask

    @property
    def min_gap_float(self) -> float:
        """min_gap converted to float nats (inf if no logical error)."""
        return self.quant.gap_to_float(self.min_gap)

    # ------------------------------------------------------------------
    # Internal: extend by n_new check rows (T becomes [[T, 0], [0, I]])
    # ------------------------------------------------------------------
    def _extend_checks(self, n_new: int, s_extra: np.ndarray) -> None:
        old_n = self.n_checks

        for k in range(n_new):
            self.T_cols.append(1 << (old_n + k))

        s_extra_int = _int_from_uint8_array(s_extra)
        self.s       |= s_extra_int << old_n
        self.s_prime |= s_extra_int << old_n

        # New rows have no pivot; b_L pads with 0 implicitly.
        self.b |= ((1 << n_new) - 1) << old_n
        self.pivot_weight.extend([self.quant.zero_weight] * n_new)

        self.n_checks += n_new

    # ------------------------------------------------------------------
    # Internal: T @ m_col in bitslice form (XOR-select of T columns)
    # ------------------------------------------------------------------
    def _T_matmul_col(self, m_col: int) -> int:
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
                   w_new: Optional[Sequence[Number]] = None,
                   verify: bool = False) -> None:
        """Add a single column (wrapper around add_columns)."""
        self.add_columns([h], s_extra, L_rows_new=L_rows_new,
                         w_new=w_new, verify=verify)

    def add_columns(self,
                    columns: list[np.ndarray],
                    s_extra: Optional[np.ndarray] = None,
                    L_rows_new: Optional[list[int]] = None,
                    w_new: Optional[Sequence[Number]] = None,
                    verify: bool = False) -> None:
        """
        Add len(columns) columns at once; columns / s_extra / L_rows_new as in
        IncrementalRREFBitslice.add_columns.  w_new: weight-domain value per
        column (already quantized), None = all zero.
        """
        if not columns:
            return

        n_cols = len(columns)
        columns = [np.asarray(c, dtype=np.uint8) for c in columns]

        max_len = max(len(c) for c in columns)
        assert max_len >= self.n_checks, (
            f"Longest column length {max_len} < current n_checks {self.n_checks}"
        )

        if w_new is None:
            w_new = [self.quant.zero_weight] * n_cols
        assert len(w_new) == n_cols, (
            f"w_new length {len(w_new)} != n_cols {n_cols}"
        )

        s_extra_orig = s_extra   # for the shadow twin

        if max_len > self.n_checks:
            n_new = max_len - self.n_checks
            assert s_extra is not None and len(s_extra) == n_new, (
                f"s_extra of length {n_new} required for {n_new} new check rows"
            )
            self._extend_checks(n_new, np.asarray(s_extra, dtype=np.uint8))
        else:
            assert s_extra is None, (
                "s_extra must be None when no new check rows are introduced"
            )

        if self.n_logical > 0:
            assert L_rows_new is not None and len(L_rows_new) == self.n_logical, (
                f"L_rows_new of length {self.n_logical} required when n_logical>0"
            )
        else:
            assert L_rows_new is None, (
                "L_rows_new must be None when n_logical == 0"
            )

        M_cols       = [_int_from_uint8_array(c) for c in columns]
        M_prime_cols = [self._T_matmul_col(m)    for m in M_cols]

        for j in range(n_cols):
            m_prime = M_prime_cols[j]
            candidates = self.b & m_prime

            if candidates == 0:
                # Dependent: every set bit of m_prime is a pivot row.
                flip_mask = 0
                for l in range(self.n_logical):
                    parity = (self.b_L[l] & m_prime).bit_count() & 1
                    if parity ^ ((int(L_rows_new[l]) >> j) & 1):
                        flip_mask |= 1 << l

                if flip_mask:
                    # Weight over m_prime itself (the whole null vector), not b_L & m_prime.
                    gap = self.quant.weight_to_gap(w_new[j])
                    m = m_prime
                    while m:
                        k = (m & -m).bit_length() - 1
                        gap = self.quant.gap_add(
                            gap, self.quant.weight_to_gap(self.pivot_weight[k])
                        )
                        m &= m - 1
                    if gap < self.min_gap:
                        self.min_gap = gap
                    self.n_logical_errors += 1
                    f = flip_mask
                    while f:
                        l = (f & -f).bit_length() - 1
                        if gap < self.min_gap_obs[l]:
                            self.min_gap_obs[l] = gap
                        self.n_logical_errors_obs[l] += 1
                        f &= f - 1
                    if self._shadow is not None:
                        self._gap_log.append(gap)
                        self._flip_log.append(flip_mask)
                else:
                    self.n_stabilizers += 1

            else:
                # Independent: lowest pivot-free row becomes the pivot.
                pivot_bit = candidates & -candidates
                pivot_row = pivot_bit.bit_length() - 1
                mask_j = m_prime ^ pivot_bit

                for k in range(j + 1, n_cols):
                    if M_prime_cols[k] & pivot_bit:
                        M_prime_cols[k] ^= mask_j

                for c in range(len(self.T_cols)):
                    if self.T_cols[c] & pivot_bit:
                        self.T_cols[c] ^= mask_j
                if self.s_prime & pivot_bit:
                    self.s_prime ^= mask_j

                self.b ^= pivot_bit
                for l in range(self.n_logical):
                    if (int(L_rows_new[l]) >> j) & 1:
                        self.b_L[l] |= pivot_bit
                self.pivot_weight[pivot_row] = w_new[j]

        self.n_bits += n_cols

        if self._shadow is not None:
            self._shadow.add_columns(
                columns, s_extra_orig,
                L_rows_new=(list(L_rows_new) if L_rows_new is not None else None),
            )
            self._shadow_w.extend(w_new)
            self._shadow_verify()

        if verify:
            self.verify()

    def is_valid(self,
                 naive: bool = False,
                 s_naive: Optional[np.ndarray] = None) -> bool:
        """True iff every pivot-free row has s_prime = 0."""
        if naive:
            assert s_naive is not None, "s_naive required when naive=True"
            s_int = _int_from_uint8_array(np.asarray(s_naive, dtype=np.uint8))
            s_prime_check = self._T_matmul_col(s_int)
        else:
            assert s_naive is None, "s_naive must be None when naive=False"
            s_prime_check = self.s_prime
        return (self.b & s_prime_check) == 0

    @staticmethod
    def merge(c1: "IncrementalRREFHardware",
              c2: "IncrementalRREFHardware",
              connecting_edges: list[np.ndarray],
              connecting_syndromes: Optional[list[Optional[np.ndarray]]] = None,
              L_rows_new: Optional[list[int]] = None,
              w_new: Optional[Sequence[Number]] = None,
              verify: bool = False) -> "IncrementalRREFHardware":
        """
        Block-diagonal merge (c2's rows shifted by c1.n_checks; row-aligned
        state concatenated or ORed, min_gap / min_gap_obs min-folded, counters
        summed), then the connecting edges go through add_columns.
        """
        assert c1.n_logical == c2.n_logical, (
            f"Cannot merge with different n_logical "
            f"({c1.n_logical} vs {c2.n_logical})"
        )
        assert c1.quant == c2.quant, (
            f"Cannot merge with different QuantConfigs "
            f"({c1.quant!r} vs {c2.quant!r})"
        )

        merged = IncrementalRREFHardware(
            n_logical=c1.n_logical, quant=c1.quant, shadow=False,
        )
        n1 = c1.n_checks
        merged.n_checks = n1 + c2.n_checks
        merged.n_bits   = c1.n_bits + c2.n_bits

        merged.T_cols = list(c1.T_cols) + [col << n1 for col in c2.T_cols]

        merged.s       = c1.s       | (c2.s       << n1)
        merged.s_prime = c1.s_prime | (c2.s_prime << n1)
        merged.b       = c1.b       | (c2.b       << n1)

        merged.b_L = [
            c1.b_L[l] | (c2.b_L[l] << n1) for l in range(c1.n_logical)
        ]
        merged.pivot_weight = list(c1.pivot_weight) + list(c2.pivot_weight)

        merged.min_gap          = min(c1.min_gap, c2.min_gap)
        merged.n_logical_errors = c1.n_logical_errors + c2.n_logical_errors
        merged.n_stabilizers    = c1.n_stabilizers    + c2.n_stabilizers
        merged.min_gap_obs = [min(a, b) for a, b in zip(c1.min_gap_obs, c2.min_gap_obs)]
        merged.n_logical_errors_obs = [
            a + b for a, b in zip(c1.n_logical_errors_obs, c2.n_logical_errors_obs)
        ]

        if c1._shadow is not None and c2._shadow is not None:
            merged._shadow = IncrementalRREFBitslice.merge(
                c1._shadow, c2._shadow, connecting_edges=[],
            )
            merged._shadow_w = list(c1._shadow_w) + list(c2._shadow_w)
            merged._gap_log  = list(c1._gap_log)  + list(c2._gap_log)
            merged._flip_log = list(c1._flip_log) + list(c2._flip_log)
            merged._shadow_verify()

        if connecting_edges:
            if connecting_syndromes is None:
                connecting_syndromes = [None] * len(connecting_edges)
            assert len(connecting_syndromes) == len(connecting_edges)
            s_extra_parts = [
                np.asarray(s, dtype=np.uint8)
                for s in connecting_syndromes
                if s is not None
            ]
            s_extra_combined = (
                np.concatenate(s_extra_parts) if s_extra_parts else None
            )
            merged.add_columns(
                connecting_edges, s_extra_combined,
                L_rows_new=L_rows_new, w_new=w_new,
            )
        else:
            assert L_rows_new is None, (
                "L_rows_new must be None when there are no connecting edges"
            )
            assert w_new is None, (
                "w_new must be None when there are no connecting edges"
            )

        if verify:
            merged.verify()

        return merged

    # ------------------------------------------------------------------
    # Debug snapshot (dense views; tests / inspection only)
    # ------------------------------------------------------------------
    def snapshot(self) -> dict:
        n = self.n_checks

        def _cols_to_matrix(cols: list[int]) -> np.ndarray:
            mat = np.zeros((n, len(cols)), dtype=np.uint8)
            for k, col in enumerate(cols):
                mat[:, k] = _uint8_array_from_int(col, n)
            return mat

        return dict(
            n_checks=n,
            n_bits=self.n_bits,
            T=_cols_to_matrix(self.T_cols),
            s=_uint8_array_from_int(self.s, n),
            s_prime=_uint8_array_from_int(self.s_prime, n),
            b=_uint8_array_from_int(self.b, n),
            b_L=[_uint8_array_from_int(x, n) for x in self.b_L],
            pivot_weight=list(self.pivot_weight),
            min_gap=self.min_gap,
            min_gap_float=self.min_gap_float,
            n_logical_errors=self.n_logical_errors,
            n_stabilizers=self.n_stabilizers,
            min_gap_obs=list(self.min_gap_obs),
            n_logical_errors_obs=list(self.n_logical_errors_obs),
        )

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    def verify(self) -> None:
        """Assert the invariants of the gap state (rank-nullity, b_L only on
        pivoted rows, +inf without logical errors, per-observable consistency);
        in shadow mode also the twin cross-check."""
        n_pivots = self.n_checks - self.b.bit_count()

        assert n_pivots + self.n_logical_errors + self.n_stabilizers == self.n_bits, (
            f"Invariant violated: rank-nullity "
            f"(n_pivots={n_pivots}, n_le={self.n_logical_errors}, "
            f"n_st={self.n_stabilizers}, n_bits={self.n_bits})"
        )

        for l in range(self.n_logical):
            assert (self.b_L[l] & self.b) == 0, (
                f"Invariant violated: b_L[{l}] marks a pivot-free row"
            )

        assert len(self.T_cols) == self.n_checks
        assert len(self.pivot_weight) == self.n_checks
        assert len(self.b_L) == self.n_logical

        if self.n_logical_errors == 0:
            assert self.min_gap == self.quant.gap_inf, (
                f"Invariant violated: min_gap={self.min_gap} with no "
                f"logical errors (expected gap_inf={self.quant.gap_inf})"
            )

        assert len(self.min_gap_obs) == len(self.n_logical_errors_obs) == self.n_logical
        for l in range(self.n_logical):
            if self.n_logical_errors_obs[l] == 0:
                assert self.min_gap_obs[l] == self.quant.gap_inf, (
                    f"Invariant violated: min_gap_obs[{l}]={self.min_gap_obs[l]} "
                    f"with no logical error on observable {l}"
                )
        if self.n_logical > 0:
            assert min(self.min_gap_obs) == self.min_gap, (
                f"Invariant violated: min(min_gap_obs)={min(self.min_gap_obs)} "
                f"!= min_gap={self.min_gap}"
            )
            assert (self.n_logical_errors == 0) == (self.logical_error_mask == 0)

        if self._shadow is not None:
            self._shadow_verify()

    # ------------------------------------------------------------------
    # Shadow cross-check (tests only)
    # ------------------------------------------------------------------
    def _ref_gap_of_z(self, z: int) -> Number:
        """Prior weight of null vector z from the twin's column weights (same QuantConfig arithmetic)."""
        gap: Optional[Number] = None
        m = z
        while m:
            k = (m & -m).bit_length() - 1
            w = self.quant.weight_to_gap(self._shadow_w[k])
            gap = w if gap is None else self.quant.gap_add(gap, w)
            m &= m - 1
        assert gap is not None, "null vector must have at least one set bit"
        return gap

    def _shadow_verify(self) -> None:
        tw = self._shadow
        assert tw is not None

        assert tw.n_checks == self.n_checks, (
            f"shadow n_checks {tw.n_checks} != {self.n_checks}"
        )
        assert tw.n_bits == self.n_bits, (
            f"shadow n_bits {tw.n_bits} != {self.n_bits}"
        )
        assert tw.T_cols == self.T_cols, "shadow T_cols mismatch"
        assert tw.b == self.b, "shadow b mismatch"
        assert tw.s == self.s, "shadow s mismatch"
        assert tw.s_prime == self.s_prime, "shadow s_prime mismatch"

        assert len(tw.Z_logical_errors) == self.n_logical_errors, (
            f"shadow |Z_le| {len(tw.Z_logical_errors)} != "
            f"n_logical_errors {self.n_logical_errors}"
        )
        assert len(tw.Z_stabilizers) == self.n_stabilizers, (
            f"shadow |Z_st| {len(tw.Z_stabilizers)} != "
            f"n_stabilizers {self.n_stabilizers}"
        )

        # b_L / pivot_weight vs the twin's pivot_map + L_rows + weights.
        for i, pm in enumerate(tw.pivot_map):
            for l in range(self.n_logical):
                expected = ((tw.L_rows[l] >> pm) & 1) if pm is not None else 0
                got = (self.b_L[l] >> i) & 1
                assert got == expected, (
                    f"b_L[{l}] bit {i} = {got}, expected {expected} "
                    f"(pivot_map[{i}]={pm})"
                )
            if pm is not None:
                assert self.pivot_weight[i] == self._shadow_w[pm], (
                    f"pivot_weight[{i}] = {self.pivot_weight[i]} != "
                    f"shadow weight {self._shadow_w[pm]} (col {pm})"
                )

        # Per-event gaps vs per-z reference gaps (same chronological order on both sides).
        assert len(self._gap_log) == len(tw.Z_logical_errors)
        for ev, z in zip(self._gap_log, tw.Z_logical_errors):
            ref = self._ref_gap_of_z(z)
            self._assert_gap_equal(ev, ref, "per-event gap")

        ref_min: Number = self.quant.gap_inf
        for z in tw.Z_logical_errors:
            g = self._ref_gap_of_z(z)
            if g < ref_min:
                ref_min = g
        self._assert_gap_equal(self.min_gap, ref_min, "min_gap")

        # Flip masks and per-observable mins / counts vs the twin.
        assert self._flip_log == list(tw.Z_logical_flips), "flip mask log mismatch"
        for l in range(self.n_logical):
            ref_min_l: Number = self.quant.gap_inf
            n_l = 0
            for z, flip in zip(tw.Z_logical_errors, tw.Z_logical_flips):
                if (flip >> l) & 1:
                    n_l += 1
                    g = self._ref_gap_of_z(z)
                    if g < ref_min_l:
                        ref_min_l = g
            assert self.n_logical_errors_obs[l] == n_l, (
                f"n_logical_errors_obs[{l}] {self.n_logical_errors_obs[l]} != {n_l}"
            )
            self._assert_gap_equal(self.min_gap_obs[l], ref_min_l, f"min_gap_obs[{l}]")

    def _assert_gap_equal(self, got: Number, ref: Number, label: str) -> None:
        if self.quant.quantized:
            assert got == ref, f"{label}: {got} != ref {ref}"
        else:
            if math.isinf(ref) or math.isinf(got):
                assert got == ref, f"{label}: {got} != ref {ref}"
            else:
                assert math.isclose(got, ref, rel_tol=1e-9, abs_tol=1e-9), (
                    f"{label}: {got} != ref {ref}"
                )
