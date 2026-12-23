"""
rref_global_hardware.py - golden model of the v1 RREF block (global detector indexing).

One engine shared by every cluster, rows indexed by detector id; logic only
(no valid signals, cycles or banking: see the SystemC RREFEngine, which is
checked against this).  Clusters partition the detectors, so T is block
diagonal per cluster and a merge is an OR of det_masks; every global plane
(b, s', b_L) is read masked by det_mask[c].  Merged ids stay aliases of the
survivor (never recycled: C must cover all clusters ever seeded in a shot).
Binary gap only: N_L and the per-observable LE_mask, no pivot weights.
"""

from __future__ import annotations

from typing import Iterable, Optional


class IncrementalRREFGlobal:
    """
    Shared RREF engine over a detector index space of `width` bits (ndet, or
    B * depth with relabelling holes), `n_logical` observables, `n_clusters`
    slots (all clusters ever seeded in a shot).

    State, reset by begin_shot:
      M_T[k]      column k of T (bit i = T[i][k]), valid once k is absorbed
      b           bit k = 1 iff row k has no pivot (always read & det_mask)
      b_L[l]      bit k = L[l, pivot fault of row k]
      s_prime     T @ s
      det_mask[c] detectors of cluster c
      N_L         logical-error null vectors this shot
      LE_mask     bit l = observable l flipped this shot (N_L > 0 <=> LE_mask != 0)
    """

    def __init__(self, width: int, n_logical: int, n_clusters: int) -> None:
        self.W: int = int(width)
        self.OBS: int = int(n_logical)
        self.C: int = int(n_clusters)
        self._full: int = (1 << self.W) - 1
        self.begin_shot()

    # ------------------------------------------------------------------
    # Per-shot lifecycle
    # ------------------------------------------------------------------
    def begin_shot(self) -> None:
        """Reset all state (the hardware's per-shot clear)."""
        self.M_T: list[int] = [0] * self.W
        self.b: int = self._full
        self.b_L: list[int] = [0] * self.OBS
        self.s_prime: int = 0
        self.det_mask: list[int] = [0] * self.C
        self.N_L: int = 0
        self.LE_mask: int = 0

        # Model-only: per-cluster attribution for the per-cluster reference comparison.
        self._n_le_per_cluster: dict[int, int] = {}
        self.n_transactions: int = 0

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def is_valid(self, cluster_id: int) -> bool:
        """True iff every pivot-free row of this cluster has s' = 0."""
        return (self.b & self.s_prime & self.det_mask[cluster_id]) == 0

    def n_checks(self, cluster_id: int) -> int:
        """Rows (detectors) owned by this cluster."""
        return self.det_mask[cluster_id].bit_count()

    def n_pivots(self, cluster_id: int) -> int:
        """Pivoted rows owned by this cluster."""
        return (self.det_mask[cluster_id] & ~self.b).bit_count()

    def n_logical_errors(self, cluster_id: int) -> int:
        """Model-only: logical-error null vectors attributed to this cluster
        (the hardware keeps only the global N_L)."""
        return self._n_le_per_cluster.get(cluster_id, 0)

    @property
    def has_logical_error(self) -> bool:
        return self.N_L > 0

    # ------------------------------------------------------------------
    # The one transaction
    # ------------------------------------------------------------------
    def add_columns(self,
                    c_ids: Iterable[int],
                    columns: list[int],
                    s_new: int,
                    L_new: Optional[list[int]] = None) -> None:
        """
        Merge the clusters in c_ids (one id for a plain growth step) and absorb
        the faults in `columns` (detector bitmasks; an all-zero column is an
        unused slot and classifies as a stabiliser).  Every id in c_ids ends up
        with the merged mask.  s_new: syndrome bits of the newly absorbed
        detectors (other bits ignored: earlier rows already hold transformed
        s').  L_new[l] bit j = fault j flips observable l; required iff
        n_logical > 0.
        """
        if not columns:
            return
        if self.OBS > 0:
            assert L_new is not None and len(L_new) == self.OBS, (
                f"L_new of length {self.OBS} required when n_logical > 0"
            )
        else:
            L_new = []

        c_ids = list(c_ids)
        assert c_ids, "at least one cluster id must participate"
        self.n_transactions += 1

        # ---- 1. merge --------------------------------------------------
        det_mask_merge = 0
        for c in c_ids:
            det_mask_merge |= self.det_mask[c]

        # ---- 2. extension ----------------------------------------------
        touched = 0
        for h in columns:
            touched |= h
        det_mask_new = touched & ~det_mask_merge
        det_mask_final = det_mask_merge | det_mask_new

        for c in c_ids:
            self.det_mask[c] = det_mask_final

        self.s_prime |= (s_new & det_mask_new)

        # Materialise the identity column of every new row (a full write: idempotent).
        m = det_mask_new
        while m:
            k = (m & -m).bit_length() - 1
            self.M_T[k] = 1 << k
            m &= m - 1

        # ---- 3. M' = T @ M; unpivoted rows contribute h & b without a read --
        M_prime: list[int] = []
        for h in columns:
            h &= det_mask_final
            acc = h & self.b
            m = h & ~self.b
            while m:
                k = (m & -m).bit_length() - 1
                acc ^= self.M_T[k]
                m &= m - 1
            M_prime.append(acc)

        # ---- 4. classification (registers only; never reads T) ----------
        n_le_before = self.N_L
        pivots: list[tuple[int, int]] = []      # (pivot_bit, mask), in order

        for j in range(len(columns)):
            candidate = det_mask_final & self.b & M_prime[j]

            if candidate == 0:
                # Dependent: logical error iff the null vector flips some observable.
                flip_mask = 0
                for l in range(self.OBS):
                    parity = (self.b_L[l] & M_prime[j]).bit_count() & 1
                    if parity ^ ((L_new[l] >> j) & 1):
                        flip_mask |= 1 << l
                if flip_mask:
                    self.N_L += 1
                    self.LE_mask |= flip_mask
                continue

            # Independent: take the lowest pivot-free row.
            pivot_bit = candidate & -candidate
            mask = M_prime[j] ^ pivot_bit

            # Later columns of this batch see the row operation.
            for k in range(j + 1, len(columns)):
                if M_prime[k] & pivot_bit:
                    M_prime[k] ^= mask

            if self.s_prime & pivot_bit:
                self.s_prime ^= mask

            for l in range(self.OBS):
                if (L_new[l] >> j) & 1:
                    self.b_L[l] |= pivot_bit

            self.b &= ~pivot_bit

            pivots.append((pivot_bit, mask))

        # ---- 5. fused T update: one pass over the cluster's columns ------
        if pivots:
            m = det_mask_final
            while m:
                k = (m & -m).bit_length() - 1
                v = self.M_T[k]
                for pivot_bit, mask in pivots:
                    if v & pivot_bit:
                        v ^= mask
                self.M_T[k] = v
                m &= m - 1

        # ---- model-only per-cluster attribution -------------------------
        merged_le = sum(self._n_le_per_cluster.get(c, 0) for c in c_ids)
        merged_le += self.N_L - n_le_before
        for c in c_ids:
            self._n_le_per_cluster[c] = merged_le

    # ------------------------------------------------------------------
    # Debug helpers (tests only)
    # ------------------------------------------------------------------
    def column_of(self, k: int) -> int:
        """T's column k, honouring the identity rule for unpivoted rows."""
        return (1 << k) if (self.b >> k) & 1 else self.M_T[k]

    def verify_block_structure(self, live_slots: Iterable[int]) -> None:
        """
        Assert that a cluster's columns carry ones only at its own rows (T is
        block diagonal per cluster).  live_slots = the active clusters only:
        merged-away slots are stale aliases and would report false violations.
        """
        owner: dict[int, int] = {}
        for c in live_slots:
            m = self.det_mask[c]
            while m:
                k = (m & -m).bit_length() - 1
                assert k not in owner or owner[k] == c, (
                    f"detector {k} claimed by live slots {owner[k]} and {c}: "
                    f"clusters must partition the detectors"
                )
                owner[k] = c
                m &= m - 1

        for k, c in owner.items():
            stray = self.M_T[k] & ~self.det_mask[c]
            assert stray == 0, (
                f"block structure violated: column {k} (cluster {c}) has bits "
                f"outside its cluster: {stray:#x}"
            )

    def verify_identity_columns(self) -> None:
        """Assert that every absorbed, unpivoted row's column is exactly e_k."""
        seen = 0
        for c in range(self.C):
            seen |= self.det_mask[c]
        m = seen & self.b
        while m:
            k = (m & -m).bit_length() - 1
            assert self.M_T[k] == (1 << k), (
                f"unpivoted column {k} is {self.M_T[k]:#x}, expected {1 << k:#x}"
            )
            m &= m - 1
