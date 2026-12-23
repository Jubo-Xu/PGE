from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

import numpy as np
import stim


# Index of t in stim detector coordinates [x, y, t, ...].
_T_COORD_INDEX = 2


class ParityCheckMatrices:
    """
    Dense parity-check matrices of a stim DEM (first stage of the reference
    chain; the input of clustering.Clustering).

    H : uint8 (n_detectors, n_faults), H[i, j] = 1 if fault j fires detector i
    L : uint8 (n_observables, n_faults), L[k, j] = 1 if fault j flips observable k
    error_data : one dict per fault column: 'prob', 'is_boundary' (<= 1 detector),
        'is_timelike' (detectors in different rounds; False for boundary),
        'detectors' (frozenset of detector ids)
    stats : 'n_detectors', 'n_observables', 'n_faults', 'decomposed',
        'size_distribution' (Counter of hyperedge sizes), 'n_boundary',
        'n_spacelike', 'n_timelike', 'prob_min', 'prob_max',
        'detectors_per_round' ({t: count})
    n_logical_check_nodes : detectors with t == -10 (logical check nodes)
    """

    def __init__(
        self,
        H: np.ndarray,
        L: np.ndarray,
        error_data: list[dict],
        stats: dict,
        n_logical_check_nodes: int = 0,
    ) -> None:
        self.H = H
        self.L = L
        self.error_data = error_data
        self.stats = stats
        self.n_logical_check_nodes = n_logical_check_nodes

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    @staticmethod
    def from_DEM(
        dem: stim.DetectorErrorModel,
        decompose: bool = False,
    ) -> "ParityCheckMatrices":
        """
        Build from a flattened DEM (no repeat blocks).  decompose=False: one
        fault column per error instruction (separators ignored); True: one
        column per ^-separated piece, with the same probability.
        """
        n_detectors   = dem.num_detectors
        n_observables = dem.num_observables

        coords = dem.get_detector_coordinates()

        detectors_per_round: dict[float, int] = defaultdict(int)
        for det_id, c in coords.items():
            if len(c) > _T_COORD_INDEX:
                detectors_per_round[c[_T_COORD_INDEX]] += 1

        all_pieces: list[tuple[float, list[stim.DemTarget]]] = []

        for inst in dem:
            if inst.type != "error":
                continue

            p = inst.args_copy()[0]

            if not decompose:
                targets = [t for t in inst.targets_copy() if not t.is_separator()]
                all_pieces.append((p, targets))
            else:
                pieces: list[list[stim.DemTarget]] = []
                current: list[stim.DemTarget] = []
                for t in inst.targets_copy():
                    if t.is_separator():
                        pieces.append(current)
                        current = []
                    else:
                        current.append(t)
                pieces.append(current)
                for piece in pieces:
                    all_pieces.append((p, piece))

        n_faults = len(all_pieces)

        H          = np.zeros((n_detectors,  n_faults), dtype=np.uint8)
        L          = np.zeros((n_observables, n_faults), dtype=np.uint8)
        error_data: list[dict] = []

        for j, (p, targets) in enumerate(all_pieces):
            det_set: set[int] = set()
            for t in targets:
                if t.is_relative_detector_id():
                    H[t.val, j] = 1
                    det_set.add(t.val)
                elif t.is_logical_observable_id():
                    L[t.val, j] = 1

            detectors = frozenset(det_set)

            if len(detectors) <= 1:
                is_boundary = True
                is_timelike = False
            else:
                is_boundary = False
                t_vals: set[float] = set()
                for det_id in detectors:
                    c = coords.get(det_id, [])
                    if len(c) > _T_COORD_INDEX:
                        t_vals.add(c[_T_COORD_INDEX])
                is_timelike = len(t_vals) > 1

            error_data.append({
                "prob":        p,
                "is_boundary": is_boundary,
                "is_timelike": is_timelike,
                "detectors":   detectors,
            })

        size_distribution: Counter = Counter(len(d["detectors"]) for d in error_data)
        n_boundary  = sum(1 for d in error_data if d["is_boundary"])
        n_timelike  = sum(1 for d in error_data if not d["is_boundary"] and d["is_timelike"])
        n_spacelike = sum(1 for d in error_data if not d["is_boundary"] and not d["is_timelike"])
        probs_arr   = np.array([d["prob"] for d in error_data], dtype=np.float64)

        stats = {
            "n_detectors":       n_detectors,
            "n_observables":     n_observables,
            "n_faults":          n_faults,
            "decomposed":        decompose,
            "size_distribution": size_distribution,
            "n_boundary":        n_boundary,
            "n_spacelike":       n_spacelike,
            "n_timelike":        n_timelike,
            "prob_min":          float(probs_arr.min()) if n_faults > 0 else 0.0,
            "prob_max":          float(probs_arr.max()) if n_faults > 0 else 0.0,
            "detectors_per_round": dict(sorted(detectors_per_round.items())),
        }

        # Logical check nodes (prior_gap_estimation's virtual detectors) carry
        # t == -10; physical detectors never have a negative t.
        n_logical_check_nodes = sum(
            1 for c in coords.values()
            if len(c) > _T_COORD_INDEX and c[_T_COORD_INDEX] == -10
        )

        return ParityCheckMatrices(H=H, L=L, error_data=error_data, stats=stats,
                                   n_logical_check_nodes=n_logical_check_nodes)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    def print_H(self, max_cols: int = 60, max_col_trunc: bool = True) -> None:
        """Print H as a 0/1 grid (rows = detectors); at most max_cols columns unless max_col_trunc=False."""
        n_det, n_faults = self.H.shape
        cols = min(n_faults, max_cols) if max_col_trunc else n_faults
        truncated = max_col_trunc and n_faults > max_cols

        print(f"H  ({n_det} detectors x {n_faults} faults)"
              + (f"  [showing first {cols} columns]" if truncated else ""))
        for i in range(n_det):
            row = "".join(str(self.H[i, j]) for j in range(cols))
            print(f"  D{i:>4d} | {row}")
        if truncated:
            print(f"  ... ({n_faults - cols} more columns not shown)")

    def print_L(self, max_cols: int = 60, max_col_trunc: bool = True) -> None:
        """Print L as a 0/1 grid (rows = observables); at most max_cols columns unless max_col_trunc=False."""
        n_obs, n_faults = self.L.shape
        cols = min(n_faults, max_cols) if max_col_trunc else n_faults
        truncated = max_col_trunc and n_faults > max_cols

        print(f"L  ({n_obs} observables x {n_faults} faults)"
              + (f"  [showing first {cols} columns]" if truncated else ""))
        for k in range(n_obs):
            row = "".join(str(self.L[k, j]) for j in range(cols))
            print(f"  L{k:>4d} | {row}")
        if truncated:
            print(f"  ... ({n_faults - cols} more columns not shown)")

    def print_stats(self) -> None:
        """Print self.stats."""
        s = self.stats
        print(f"decomposed           : {s['decomposed']}")
        print(f"n_detectors          : {s['n_detectors']}")
        print(f"n_observables        : {s['n_observables']}")
        print(f"n_faults             : {s['n_faults']}")
        print(f"H shape              : {self.H.shape}")
        print(f"L shape              : {self.L.shape}")
        print(f"prob range           : [{s['prob_min']:.3e}, {s['prob_max']:.3e}]")
        print()
        print("Hyperedge size distribution (detectors per fault column):")
        for sz in sorted(s["size_distribution"]):
            print(f"  |edge|={sz:2d}  ->  {s['size_distribution'][sz]} faults")
        print()
        print(f"Boundary faults (<=1 detector) : {s['n_boundary']}")
        print(f"Spacelike faults (same t)       : {s['n_spacelike']}")
        print(f"Timelike faults (diff t)        : {s['n_timelike']}")
        print()
        print("Detectors per round (t coordinate):")
        for t, count in s["detectors_per_round"].items():
            print(f"  t={t:.1f}  ->  {count} detectors")
