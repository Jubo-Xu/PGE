import numpy as np
from typing import Optional

from incremental_rref import IncrementalRREF


class IncrementalRREFBatch(IncrementalRREF):
    """
    IncrementalRREF with add_columns: k columns in one pass (one T @ M
    product, then column reduction with the row operations propagated into
    the not yet processed columns).  add_column, is_valid and verify are
    inherited; merge returns an IncrementalRREFBatch and adds the connecting
    edges with one add_columns call.  add_columns([h], s_extra) gives the same
    state as add_column(h, s_extra).
    """

    def add_columns(self,
                    columns: list[np.ndarray],
                    s_extra: Optional[np.ndarray] = None,
                    verify: bool = False) -> None:
        """
        Add k columns at once.  All vectors are built against one shared check
        index map; shorter ones are zero-padded to the longest (length
        n_checks + n_new).  s_extra holds the syndrome bits of the n_new new
        rows in index order (required iff there are new rows).  verify=True
        runs self.verify() afterwards.
        """
        if not columns:
            return

        n_cols = len(columns)
        columns = [np.asarray(c, dtype=np.uint8) for c in columns]

        max_len = max(len(c) for c in columns)

        assert max_len >= self.n_checks, (
            f"Longest column length {max_len} < current n_checks {self.n_checks}"
        )

        M = np.zeros((max_len, n_cols), dtype=np.uint8)
        for j, c in enumerate(columns):
            M[:len(c), j] = c

        n_old = self.n_checks

        if max_len > self.n_checks:
            n_new = max_len - self.n_checks
            new_n = self.n_checks + n_new

            assert s_extra is not None and len(s_extra) == n_new, (
                f"s_extra of length {n_new} required for {n_new} new check rows"
            )
            s_extra = np.asarray(s_extra, dtype=np.uint8)

            # New rows as in add_column: T block-diagonal, s_extra appended
            # to s and s'.
            T_new = np.zeros((new_n, new_n), dtype=np.uint8)
            if self.n_checks > 0:
                T_new[:self.n_checks, :self.n_checks] = self.T
            T_new[self.n_checks:, self.n_checks:] = np.eye(n_new, dtype=np.uint8)
            self.T = T_new

            U_new = np.zeros((new_n, self.U.shape[1]), dtype=np.uint8)
            if self.n_checks > 0 and self.U.shape[1] > 0:
                U_new[:self.n_checks, :] = self.U
            self.U = U_new

            H_new = np.zeros((new_n, self.n_bits), dtype=np.uint8)
            if self.n_checks > 0 and self.n_bits > 0:
                H_new[:self.n_checks, :] = self.H
            self.H = H_new

            self.s       = np.concatenate([self.s,       s_extra])
            self.s_prime = np.concatenate([self.s_prime, s_extra])

            self.pivot_map.extend([None] * n_new)
            self.n_checks = new_n

        else:
            assert s_extra is None, (
                "s_extra must be None when no new check rows are introduced"
            )

        M_prime = (self.T @ M) % 2

        # If no column touches a pre-existing row, no pivot can appear there:
        # scan from n_old.
        if n_old > 0 and np.all(M_prime[:n_old, :] == 0):
            pivot_scan_start = n_old
        else:
            pivot_scan_start = 0

        for idx in range(len(self.Z)):
            self.Z[idx] = np.concatenate(
                [self.Z[idx], np.zeros(n_cols, dtype=np.uint8)]
            )

        # Column reduction; column j already carries the row operations of
        # the independent columns before it.  New bit j has H column n_bits + j.
        for j in range(n_cols):

            pivot_row = None
            for i in range(pivot_scan_start, self.n_checks):
                if M_prime[i, j] == 1 and self.pivot_map[i] is None:
                    pivot_row = i
                    break

            if pivot_row is None:
                z = np.zeros(self.n_bits + n_cols, dtype=np.uint8)
                z[self.n_bits + j] = 1
                for i in range(self.n_checks):
                    if M_prime[i, j] == 1:
                        z[self.pivot_map[i]] = 1
                self.Z.append(z)

                if self.free_region_store:
                    self.U = np.hstack([self.U, M_prime[:, j].reshape(-1, 1)])

            else:
                # Row operations onto the remaining columns, T, U and s'.
                for l in range(self.n_checks):
                    if l != pivot_row and M_prime[l, j] == 1:
                        if j + 1 < n_cols:
                            M_prime[l, j + 1:] ^= M_prime[pivot_row, j + 1:]
                        self.T[l]       ^= self.T[pivot_row]
                        self.U[l]       ^= self.U[pivot_row]
                        self.s_prime[l] ^= self.s_prime[pivot_row]

                e_pivot = np.zeros(self.n_checks, dtype=np.uint8)
                e_pivot[pivot_row] = 1
                self.U = np.hstack([self.U, e_pivot.reshape(-1, 1)])

                self.pivot_map[pivot_row] = self.n_bits + j

        self.H = np.hstack([self.H, M])
        self.n_bits += n_cols

        if verify:
            self.verify()

    @staticmethod
    def merge(c1: 'IncrementalRREF',
              c2: 'IncrementalRREF',
              connecting_edges: list[np.ndarray],
              connecting_syndromes: Optional[list[Optional[np.ndarray]]] = None,
              verify: bool = False) -> 'IncrementalRREFBatch':
        """
        IncrementalRREF.merge returning an IncrementalRREFBatch, with all
        connecting edges (built against one unified check index map) added by
        one add_columns call; the non-None entries of connecting_syndromes are
        concatenated in order as its s_extra.
        """
        assert c1.free_region_store == c2.free_region_store, (
            "Cannot merge clusters with different free_region_store strategies"
        )
        merged = IncrementalRREFBatch(free_region_store=c1.free_region_store)

        n1_checks = c1.n_checks
        n2_checks = c2.n_checks
        n1_bits   = c1.n_bits
        n2_bits   = c2.n_bits
        merged.n_checks = n1_checks + n2_checks
        merged.n_bits   = n1_bits   + n2_bits

        # Block-diagonal state as in the parent (U by its own column count,
        # pivot_map and Z by H columns).
        merged.T = np.zeros((merged.n_checks, merged.n_checks), dtype=np.uint8)
        merged.T[:n1_checks, :n1_checks] = c1.T
        merged.T[n1_checks:, n1_checks:] = c2.T

        u1_cols = c1.U.shape[1]
        u2_cols = c2.U.shape[1]
        merged.U = np.zeros((merged.n_checks, u1_cols + u2_cols), dtype=np.uint8)
        merged.U[:n1_checks, :u1_cols] = c1.U
        merged.U[n1_checks:, u1_cols:] = c2.U

        merged.H = np.zeros((merged.n_checks, merged.n_bits), dtype=np.uint8)
        merged.H[:n1_checks, :n1_bits] = c1.H
        merged.H[n1_checks:, n1_bits:] = c2.H

        pivot_map_c2_shifted = [
            (p + n1_bits if p is not None else None) for p in c2.pivot_map
        ]
        merged.pivot_map = list(c1.pivot_map) + pivot_map_c2_shifted

        merged.Z = []
        for z in c1.Z:
            merged.Z.append(np.concatenate([z, np.zeros(n2_bits, dtype=np.uint8)]))
        for z in c2.Z:
            merged.Z.append(np.concatenate([np.zeros(n1_bits, dtype=np.uint8), z]))

        merged.s       = np.concatenate([c1.s, c2.s])
        merged.s_prime = np.concatenate([c1.s_prime, c2.s_prime])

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
            merged.add_columns(connecting_edges, s_extra_combined)

        if verify:
            merged.verify()

        return merged
