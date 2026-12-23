"""
test_rref_hardware.py - IncrementalRREFHardware + QuantConfig.

QuantConfig unit tests (rounding, clamping, the all-ones inf sentinel,
saturating adds, width validation); explicit datapath cases with
hand-computed gaps; hypothesis sequences and merges in shadow mode, where
every operation is cross-checked against an IncrementalRREFBitslice twin,
swept over float and several fixed-point configs.
"""

import math
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parent))            # algorithms/pge_jit
sys.path.insert(0, str(_HERE.parent.parent))     # algorithms

import numpy as np
import pytest
from hypothesis import given, settings, strategies as st, HealthCheck

from quantization_hardware import QuantConfig                  # type: ignore
from incremental_rref_hardware import IncrementalRREFHardware  # type: ignore


# Quant configs swept by the property tests

QUANT_CONFIGS = [
    QuantConfig.float64(),
    QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16),   # baseline
    QuantConfig.fixed(frac_bits=2, weight_bits=6, gap_bits=10),
    QuantConfig.fixed(frac_bits=0, weight_bits=4, gap_bits=6),    # coarse
    QuantConfig.fixed(frac_bits=0, weight_bits=4, gap_bits=4),    # saturates
]


# 1. QuantConfig unit tests

class TestQuantConfig:

    def test_float_mode_identity(self):
        q = QuantConfig.float64()
        assert not q.quantized
        assert q.quantize_weight(6.283) == 6.283
        assert q.gap_add(1.5, 2.5) == 4.0
        assert q.gap_inf == float('inf')
        assert q.gap_to_float(float('inf')) == float('inf')

    def test_round_to_nearest(self):
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16)
        assert q.delta == 1 / 16
        assert q.quantize_weight(6.0) == 96          # 6 / (1/16)
        assert q.quantize_weight(6.04) == 97         # 96.64 -> rounds to 97
        assert q.weight_to_float(96) == 6.0

    def test_negative_clamped_to_zero(self):
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8)
        assert q.quantize_weight(-3.0) == 0
        assert q.quantize_weight(float('-inf')) == 0

    def test_inf_sentinel(self):
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16)
        assert q.weight_inf == 255
        assert q.quantize_weight(float('inf')) == 255
        # Large finite values clamp to the largest FINITE word.
        assert q.quantize_weight(1e9) == 254 == q.weight_max_finite
        # Widening maps sentinel to sentinel.
        assert q.weight_to_gap(255) == q.gap_inf == 65535
        assert q.weight_to_gap(254) == 254
        # inf is absorbing under the saturating add.
        assert q.gap_add(q.gap_inf, 3) == q.gap_inf
        assert q.gap_to_float(q.gap_inf) == float('inf')

    def test_saturating_add_finite(self):
        q = QuantConfig.fixed(frac_bits=0, weight_bits=4, gap_bits=4)
        # gap_max_finite = 14; finite sums never reach the inf code 15.
        assert q.gap_add(10, 10) == 14
        assert q.gap_add(7, 7) == 14
        assert q.gap_add(7, 6) == 13
        # Associativity / order-independence of the saturating fold.
        a = q.gap_add(q.gap_add(9, 9), 1)
        b = q.gap_add(9, q.gap_add(9, 1))
        assert a == b == 14

    def test_width_validation(self):
        with pytest.raises(ValueError):
            QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=6)
        with pytest.raises(ValueError):
            QuantConfig.fixed(frac_bits=4, weight_bits=8, vw_bits=6)
        with pytest.raises(ValueError):
            QuantConfig.fixed(frac_bits=-1, weight_bits=8)

    def test_threshold_quantization(self):
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16)
        assert q.quantize_gap_threshold(5.0) == 80
        assert q.quantize_gap_threshold(-1.0) == 0


# 2. Explicit IncrementalRREFHardware unit tests

def _col(*bits):
    return np.array(bits, dtype=np.uint8)


class TestHardwareRREFExplicit:

    def test_empty(self):
        fg = IncrementalRREFHardware(n_logical=1, shadow=True)
        assert fg.n_checks == 0 and fg.n_bits == 0
        assert not fg.has_logical_error
        assert fg.min_gap_float == float('inf')
        assert fg.is_valid()
        fg.verify()

    def test_single_pivot_marks_bL_and_weight(self):
        fg = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[6.0], verify=True)
        assert fg.n_checks == 1 and fg.n_bits == 1
        assert fg.b == 0                       # row 0 got a pivot
        assert fg.b_L[0] == 1                  # pivot fault flips L0
        assert fg.pivot_weight[0] == 6.0
        assert fg.n_logical_errors == 0 and fg.n_stabilizers == 0
        assert fg.min_gap_float == float('inf')

    def test_duplicate_column_logical_error(self):
        """Duplicate column with opposite L bits: logical error, gap w0 + w1."""
        fg = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[6.0], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[0], w_new=[2.5], verify=True)
        assert fg.n_logical_errors == 1 and fg.n_stabilizers == 0
        assert fg.min_gap == 8.5

    def test_duplicate_column_stabilizer(self):
        """Same L bit on both copies -> parity cancels -> stabilizer."""
        fg = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[6.0], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[1], w_new=[2.5], verify=True)
        assert fg.n_logical_errors == 0 and fg.n_stabilizers == 1
        assert fg.min_gap_float == float('inf')

    def test_zero_column_alone_is_the_null_vector(self):
        """All-zero column: m' = 0, z = {j} alone, gap = w_j."""
        fg = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[0], w_new=[6.0], verify=True)
        fg.add_columns([_col(0)], L_rows_new=[1], w_new=[3.25], verify=True)
        assert fg.n_logical_errors == 1
        assert fg.min_gap == 3.25

    def test_multi_observable_or(self):
        """Flip on ANY observable classifies as logical error (single gap)."""
        fg = IncrementalRREFHardware(n_logical=2, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1, 0], w_new=[4.0], verify=True)
        # Duplicate: obs0 parity 1^1=0 (no flip), obs1 parity 0^1=1 (flip).
        fg.add_columns([_col(1)], L_rows_new=[1, 1], w_new=[1.5], verify=True)
        assert fg.n_logical_errors == 1
        assert fg.min_gap == 5.5
        # Per observable: only obs1 is flipped.
        assert fg.logical_error_mask == 0b10
        assert fg.n_logical_errors_obs == [0, 1]
        assert fg.min_gap_obs == [float('inf'), 5.5]

    def test_per_obs_one_null_vector_flips_both(self):
        """A null vector flipping two observables is folded into both."""
        fg = IncrementalRREFHardware(n_logical=2, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1, 1], w_new=[4.0], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[0, 0], w_new=[1.5], verify=True)
        assert fg.n_logical_errors == 1
        assert fg.logical_error_mask == 0b11
        assert fg.n_logical_errors_obs == [1, 1]
        assert fg.min_gap_obs == [5.5, 5.5]

    def test_per_obs_separate_minima(self):
        """Two null vectors flipping different observables: block min = smaller, each keeps its own."""
        fg = IncrementalRREFHardware(n_logical=2, shadow=True)
        fg.add_columns([_col(1, 0), _col(0, 1)], s_extra=_col(0, 0),
                       L_rows_new=[0b01, 0b10], w_new=[4.0, 7.0], verify=True)
        # dup of column 0: flips obs0 only (gap 4 + 1)
        fg.add_columns([_col(1, 0)], L_rows_new=[0, 0], w_new=[1.0], verify=True)
        # dup of column 1: flips obs1 only (gap 7 + 2)
        fg.add_columns([_col(0, 1)], L_rows_new=[0, 0], w_new=[2.0], verify=True)
        assert fg.n_logical_errors == 2
        assert fg.min_gap == 5.0
        assert fg.min_gap_obs == [5.0, 9.0]
        assert fg.n_logical_errors_obs == [1, 1]
        assert fg.logical_error_mask == 0b11

    def test_per_obs_merge_folds_elementwise(self):
        fg1 = IncrementalRREFHardware(n_logical=2, shadow=True)
        fg1.add_columns([_col(1)], s_extra=_col(0),
                        L_rows_new=[1, 0], w_new=[6.0], verify=True)
        fg1.add_columns([_col(1)], L_rows_new=[0, 0], w_new=[2.0], verify=True)   # obs0, 8
        fg2 = IncrementalRREFHardware(n_logical=2, shadow=True)
        fg2.add_columns([_col(1)], s_extra=_col(0),
                        L_rows_new=[0, 1], w_new=[5.0], verify=True)
        fg2.add_columns([_col(1)], L_rows_new=[0, 0], w_new=[1.0], verify=True)   # obs1, 6
        m = IncrementalRREFHardware.merge(fg1, fg2, connecting_edges=[], verify=True)
        assert m.min_gap == 6.0
        assert m.min_gap_obs == [8.0, 6.0]
        assert m.n_logical_errors_obs == [1, 1]
        assert m.logical_error_mask == 0b11

    def test_quantized_exact_gap(self):
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16)
        fg = IncrementalRREFHardware(n_logical=1, quant=q, shadow=True)
        w0 = q.quantize_weight(6.0)     # 96
        w1 = q.quantize_weight(2.5)     # 40
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[w0], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[0], w_new=[w1], verify=True)
        assert fg.min_gap == 136                       # exact: 96 + 40
        assert fg.min_gap_float == 8.5                 # 136 / 16

    def test_quantized_gap_saturation(self):
        """Narrow gap domain: the sum saturates to gap_max_finite, not to the inf sentinel."""
        q = QuantConfig.fixed(frac_bits=0, weight_bits=4, gap_bits=4)
        fg = IncrementalRREFHardware(n_logical=1, quant=q, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[10], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[0], w_new=[10], verify=True)
        assert fg.n_logical_errors == 1
        assert fg.min_gap == q.gap_max_finite == 14    # 20 saturated
        assert fg.min_gap_float == 14.0                # finite, NOT inf

    def test_infinite_weight_gives_inf_gap(self):
        """An inf-weight fault in the null vector gives gap inf; the logical error still counts."""
        q = QuantConfig.fixed(frac_bits=4, weight_bits=8, gap_bits=16)
        fg = IncrementalRREFHardware(n_logical=1, quant=q, shadow=True)
        w_inf = q.quantize_weight(float('inf'))
        fg.add_columns([_col(1)], s_extra=_col(0),
                       L_rows_new=[1], w_new=[w_inf], verify=True)
        fg.add_columns([_col(1)], L_rows_new=[0],
                       w_new=[q.quantize_weight(2.0)], verify=True)
        assert fg.n_logical_errors == 1
        assert fg.has_logical_error
        assert fg.min_gap == q.gap_inf
        assert fg.min_gap_float == float('inf')

    def test_merge_no_connecting(self):
        fg1 = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg1.add_columns([_col(1)], s_extra=_col(1),
                        L_rows_new=[1], w_new=[6.0], verify=True)
        fg1.add_columns([_col(1)], L_rows_new=[0], w_new=[2.0], verify=True)

        fg2 = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg2.add_columns([_col(1)], s_extra=_col(0),
                        L_rows_new=[0], w_new=[5.0], verify=True)

        m = IncrementalRREFHardware.merge(fg1, fg2, connecting_edges=[],
                                          verify=True)
        assert m.n_checks == 2 and m.n_bits == 3
        assert m.min_gap == 8.0                        # from fg1
        assert m.n_logical_errors == 1
        assert m.pivot_weight == [6.0, 5.0]

    def test_merge_with_connecting_edge_cross_cluster_z(self):
        """Connecting edge dependent on pivots of both halves: the gap spans the seam."""
        fg1 = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg1.add_columns([_col(1)], s_extra=_col(0),
                        L_rows_new=[1], w_new=[6.0], verify=True)
        fg2 = IncrementalRREFHardware(n_logical=1, shadow=True)
        fg2.add_columns([_col(1)], s_extra=_col(0),
                        L_rows_new=[0], w_new=[5.0], verify=True)

        # Connecting edge touches both rows -> m' = {0, 1}, dependent.
        # flip = b_L(row0)=1 ^ b_L(row1)=0 ^ L_new=0 = 1 -> logical error.
        m = IncrementalRREFHardware.merge(
            fg1, fg2,
            connecting_edges=[_col(1, 1)],
            L_rows_new=[0], w_new=[1.0],
            verify=True,
        )
        assert m.n_logical_errors == 1
        assert m.min_gap == 12.0                       # 6 + 5 + 1

    def test_n_logical_zero_everything_is_stabilizer(self):
        fg = IncrementalRREFHardware(n_logical=0, shadow=True)
        fg.add_columns([_col(1)], s_extra=_col(0), w_new=[6.0], verify=True)
        fg.add_columns([_col(1)], w_new=[2.0], verify=True)
        assert fg.n_logical_errors == 0 and fg.n_stabilizers == 1
        assert fg.min_gap_float == float('inf')


# 3. Hypothesis property tests (shadow-mode equivalence)

def _random_scenario(seed: int,
                     n_logical: int,
                     quant: QuantConfig,
                     n_batches: int) -> IncrementalRREFHardware:
    """Random add_columns batches; the shadow twin checks equivalence after every call."""
    rng = np.random.default_rng(seed)
    fg = IncrementalRREFHardware(n_logical=n_logical, quant=quant, shadow=True)

    for _ in range(n_batches):
        n_cols = int(rng.integers(1, 4))
        n_new = int(rng.integers(0, 3))
        if fg.n_checks == 0 and n_new == 0:
            n_new = 1
        total = fg.n_checks + n_new

        columns = [(rng.random(total) < 0.45).astype(np.uint8)
                   for _ in range(n_cols)]
        s_extra = ((rng.random(n_new) < 0.5).astype(np.uint8)
                   if n_new > 0 else None)
        L_rows_new = ([int(rng.integers(0, 1 << n_cols))
                       for _ in range(n_logical)]
                      if n_logical > 0 else None)
        # 5 % infinite weights exercise the sentinel.
        w_new = [
            quant.quantize_weight(
                float('inf') if rng.random() < 0.05
                else float(rng.uniform(3.0, 10.0))
            )
            for _ in range(n_cols)
        ]

        fg.add_columns(columns, s_extra, L_rows_new=L_rows_new,
                       w_new=w_new, verify=True)

        assert fg.is_valid() == fg._shadow.is_valid()

    return fg


@settings(max_examples=60, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31 - 1),
    n_logical=st.integers(0, 3),
    quant_idx=st.integers(0, len(QUANT_CONFIGS) - 1),
    n_batches=st.integers(1, 6),
)
def test_random_add_columns_matches_bitslice(seed, n_logical,
                                             quant_idx, n_batches):
    _random_scenario(seed, n_logical, QUANT_CONFIGS[quant_idx], n_batches)


@settings(max_examples=40, deadline=None,
          suppress_health_check=[HealthCheck.too_slow])
@given(
    seed=st.integers(0, 2**31 - 1),
    n_logical=st.integers(0, 3),
    quant_idx=st.integers(0, len(QUANT_CONFIGS) - 1),
    n_connect=st.integers(0, 3),
)
def test_random_merge_matches_bitslice(seed, n_logical,
                                       quant_idx, n_connect):
    quant = QUANT_CONFIGS[quant_idx]
    rng = np.random.default_rng(seed)

    c1 = _random_scenario(seed * 2 + 1, n_logical, quant,
                          n_batches=int(rng.integers(1, 4)))
    c2 = _random_scenario(seed * 2 + 2, n_logical, quant,
                          n_batches=int(rng.integers(1, 4)))

    n_total = c1.n_checks + c2.n_checks
    edges = [(rng.random(n_total) < 0.4).astype(np.uint8)
             for _ in range(n_connect)]
    if n_connect > 0:
        L_rows_new = ([int(rng.integers(0, 1 << n_connect))
                       for _ in range(n_logical)]
                      if n_logical > 0 else None)
        w_new = [quant.quantize_weight(float(rng.uniform(3.0, 10.0)))
                 for _ in range(n_connect)]
    else:
        L_rows_new = None
        w_new = None

    merged = IncrementalRREFHardware.merge(
        c1, c2, connecting_edges=edges,
        L_rows_new=L_rows_new, w_new=w_new, verify=True,
    )
    assert merged.is_valid() == merged._shadow.is_valid()


if __name__ == '__main__':
    raise SystemExit(pytest.main([__file__, '-q']))
