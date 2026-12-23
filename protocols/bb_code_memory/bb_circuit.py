"""Bivariate-bicycle (BB) code memory circuits.

Code construction and syndrome-extraction schedule adapted from
SlidingWindowDecoder (Anqi Gong, MIT License,
https://github.com/gongaa/SlidingWindowDecoder: ``src/codes_q.py::
create_bivariate_bicycle_codes`` and ``src/build_circuit.py::build_circuit``),
which in turn follows the IBM schedule of Bravyi et al., "High-threshold and
low-overhead fault-tolerant quantum memory", Nature 627 (2024).

Differences from the reference: the circuit is built ideal (noise from
``protocols/common.add_noise``); repeated rounds are a ``REPEAT`` block with
``SHIFT_COORDS``; qubits and detectors carry coordinates from the l x m torus layout
(block index ``q = i*m + j`` at ``(2i + dx, 2j + dy)``, ``(dx, dy)`` = (0,0) X check,
(1,0) left data, (0,1) right data, (1,1) Z check; detectors ``(x, y, round)``); the
logical bases are symplectically paired (``lx @ lz.T = I`` over GF(2)), so observable
``i`` names the same logical qubit in both bases.

A BB code is ``l, m`` and the polynomials ``A``, ``B``, each a sum of three monomials
in ``x`` (order ``l``) and ``y`` (order ``m``); [[72,12,6]] is ``l=m=6, A=x^3+y+y^2,
B=y^3+x+x^2``.
"""

from __future__ import annotations

import dataclasses
import re

import numpy as np
import stim
from ldpc import mod2

Monomial = tuple[str, int]          # ('x', 3) means x^3; ('1', 0) means 1

PRESETS: dict[str, tuple[int, int, str, str]] = {
    # name: (l, m, A, B) from Bravyi et al. Table 3
    "[[72,12,6]]":   (6,  6,  "x^3+y+y^2",   "y^3+x+x^2"),
    "[[90,8,10]]":   (15, 3,  "x^9+y+y^2",   "1+x^2+x^7"),
    "[[108,8,10]]":  (9,  6,  "x^3+y+y^2",   "y^3+x+x^2"),
    "[[144,12,12]]": (12, 6,  "x^3+y+y^2",   "y^3+x+x^2"),
    "[[288,12,18]]": (12, 12, "x^3+y^2+y^7", "y^3+x+x^2"),
}

# (dx, dy) of each block on the 2l x 2m grid
BLOCK_OFFSET = {"xcheck": (0, 0), "ldata": (1, 0), "rdata": (0, 1), "zcheck": (1, 1)}


def parse_poly(text: str) -> list[Monomial]:
    """``'x^3+y+y^2' -> [('x',3), ('y',1), ('y',2)]`` (term order kept)."""
    terms = []
    for term in text.replace(" ", "").split("+"):
        if term == "1":
            terms.append(("1", 0))
            continue
        m = re.fullmatch(r"([xy])(?:\^(\d+))?", term)
        if not m:
            raise ValueError(f"bad monomial {term!r} in polynomial {text!r}")
        terms.append((m.group(1), int(m.group(2) or 1)))
    if len(terms) != 3:
        raise ValueError(f"polynomial {text!r} must have exactly three terms for the IBM schedule")
    return terms


def _cyclic_shift(n: int) -> np.ndarray:
    return np.roll(np.eye(n, dtype=np.uint8), 1, axis=1)


@dataclasses.dataclass
class BBCode:
    l: int
    m: int
    a_terms: list[Monomial]
    b_terms: list[Monomial]
    A: list[np.ndarray]     # the three monomial matrices of A (n/2 x n/2 permutations)
    B: list[np.ndarray]
    hx: np.ndarray          # [A | B]
    hz: np.ndarray          # [B^T | A^T]
    lx: np.ndarray          # k x n, logical X basis (rows of ker(hz) outside rowspace(hx))
    lz: np.ndarray          # k x n, logical Z basis, paired so that lx @ lz.T = I

    @property
    def n(self) -> int:
        return self.hx.shape[1]

    @property
    def k(self) -> int:
        return self.lz.shape[0]

    def block_xy(self, q: int, block: str) -> tuple[int, int]:
        """Grid position of block index ``q`` (0 <= q < l*m) of the given block."""
        i, j = divmod(q, self.m)
        dx, dy = BLOCK_OFFSET[block]
        return 2 * i + dx, 2 * j + dy


def bb_code(l: int, m: int, a_poly: str, b_poly: str) -> BBCode:
    x = np.kron(_cyclic_shift(l), np.eye(m, dtype=np.uint8))
    y = np.kron(np.eye(l, dtype=np.uint8), _cyclic_shift(m))

    def mono(t: Monomial) -> np.ndarray:
        var, pw = t
        if var == "1":
            return np.eye(l * m, dtype=np.uint8)
        return np.linalg.matrix_power(x if var == "x" else y, pw).astype(np.uint8)

    a_terms, b_terms = parse_poly(a_poly), parse_poly(b_poly)
    A = [mono(t) for t in a_terms]
    B = [mono(t) for t in b_terms]
    A_sum = (A[0] + A[1] + A[2]) % 2
    B_sum = (B[0] + B[1] + B[2]) % 2
    hx = np.hstack((A_sum, B_sum)).astype(np.uint8)
    hz = np.hstack((B_sum.T, A_sum.T)).astype(np.uint8)
    if np.any(hx @ hz.T % 2):
        raise ValueError("CSS condition violated: A and B must commute")
    lx = _logicals(hz, hx)
    lz = _logicals(hx, hz)
    lz = _pair_logicals(lx, lz)
    return BBCode(l, m, a_terms, b_terms, A, B, hx, hz, lx, lz)


def _logicals(h_other: np.ndarray, h_same: np.ndarray) -> np.ndarray:
    """Rows of ``ker(h_other)`` outside ``rowspace(h_same)`` (reference ``compute_logicals``)."""
    dense = lambda a: (a.toarray() if hasattr(a, "toarray") else np.asarray(a)).astype(np.uint8)
    ker = dense(mod2.nullspace(h_other))
    basis = dense(mod2.row_basis(h_same))
    stack = np.vstack([basis, ker])
    pivots = mod2.row_echelon(stack.T)[3]          # pivot columns of stack.T = pivot rows of stack
    keep = [i for i in range(basis.shape[0], stack.shape[0]) if i in pivots]
    return stack[keep]


def _pair_logicals(lx: np.ndarray, lz: np.ndarray) -> np.ndarray:
    """Re-base ``lz`` so that ``lx @ lz.T = I`` over GF(2): ``lz' = S^-T @ lz`` with
    ``S = lx @ lz.T`` (a row transform, so the rows still span the logical Z group)."""
    S = (lx.astype(np.int64) @ lz.T.astype(np.int64)) % 2
    S_inv = np.asarray(mod2.inverse(S.astype(np.uint8)), dtype=np.int64)
    lz_paired = (S_inv.T @ lz.astype(np.int64)) % 2
    check = (lx.astype(np.int64) @ lz_paired.T) % 2
    if not np.array_equal(check, np.eye(lx.shape[0], dtype=np.int64)):
        raise RuntimeError("symplectic pairing of the logical bases failed")
    return lz_paired.astype(np.uint8)


def _perm_targets(p: np.ndarray) -> np.ndarray:
    """For a permutation matrix, ``out[i]`` = the column with the 1 in row ``i``."""
    rows, cols = np.nonzero(p)
    return cols[np.argsort(rows)]


def memory_circuit(code: BBCode, rounds: int, basis: str = "Z",
                   detect_both: bool = False) -> stim.Circuit:
    """Ideal ``rounds``-round memory circuit (IBM schedule).  Detectors on the checks of
    ``basis`` only; ``detect_both`` adds the other basis from the second round on."""
    if basis not in ("X", "Z"):
        raise ValueError("basis must be X or Z")
    if rounds < 1:
        raise ValueError("rounds must be >= 1")
    z_basis = basis == "Z"
    n = code.n
    h = n // 2
    A1, A2, A3 = (_perm_targets(a) for a in code.A)
    B1, B2, B3 = (_perm_targets(b) for b in code.B)
    A1T, A2T, A3T = (_perm_targets(a.T) for a in code.A)
    B1T, B2T, B3T = (_perm_targets(b.T) for b in code.B)

    xck = lambda i: i            # X-check ancillas (|+>, CNOT controls)
    ldat = lambda i: h + i       # left data block
    rdat = lambda i: n + i       # right data block
    zck = lambda i: 3 * h + i    # Z-check ancillas (|0>, CNOT targets)

    c = stim.Circuit()
    for block, q in (("xcheck", xck), ("ldata", ldat), ("rdata", rdat), ("zcheck", zck)):
        for i in range(h):
            c.append("QUBIT_COORDS", [q(i)], list(code.block_xy(i, block)))

    def cx_layer(circ: stim.Circuit, pairs: list[tuple[int, int]]) -> None:
        circ.append("CX", [q for pair in pairs for q in pair])
        circ.append("TICK")

    def detectors(circ: stim.Circuit, block: str, compare: bool) -> None:
        # this basis' checks are the last h records; the previous round's n records earlier
        for i in range(h):
            recs = [stim.target_rec(-h + i)]
            if compare:
                recs.append(stim.target_rec(-n - h + i))
            x, y = code.block_xy(i, block)
            circ.append("DETECTOR", recs, [x, y, 0])

    def round_body(circ: stim.Circuit, first: bool) -> None:
        if first:
            # X-check ancillas: |0> -> |+> during the first CNOT layer
            circ.append("H", [xck(i) for i in range(h)])
        # the eight layers of the IBM schedule
        cx_layer(circ, [(rdat(A1T[i]), zck(i)) for i in range(h)])
        cx_layer(circ, [(xck(i), ldat(A2[i])) for i in range(h)] + [(rdat(A3T[i]), zck(i)) for i in range(h)])
        cx_layer(circ, [(xck(i), rdat(B2[i])) for i in range(h)] + [(ldat(B1T[i]), zck(i)) for i in range(h)])
        cx_layer(circ, [(xck(i), rdat(B1[i])) for i in range(h)] + [(ldat(B2T[i]), zck(i)) for i in range(h)])
        cx_layer(circ, [(xck(i), rdat(B3[i])) for i in range(h)] + [(ldat(B3T[i]), zck(i)) for i in range(h)])
        cx_layer(circ, [(xck(i), ldat(A1[i])) for i in range(h)] + [(rdat(A2T[i]), zck(i)) for i in range(h)])
        circ.append("CX", [q for i in range(h) for q in (xck(i), ldat(A3[i]))])
        circ.append("MR", [zck(i) for i in range(h)])
        if not first:
            circ.append("SHIFT_COORDS", [], [0, 0, 1])
        if z_basis:
            detectors(circ, "zcheck", compare=not first)
        elif detect_both and not first:
            detectors(circ, "zcheck", compare=True)
        circ.append("TICK")
        circ.append("MRX", [xck(i) for i in range(h)])
        if not z_basis:
            detectors(circ, "xcheck", compare=not first)
        elif detect_both and not first:
            detectors(circ, "xcheck", compare=True)
        circ.append("TICK")

    # preparation
    c.append("R", [xck(i) for i in range(h)] + [zck(i) for i in range(h)])
    c.append("R" if z_basis else "RX", [ldat(i) for i in range(h)] + [rdat(i) for i in range(h)])
    c.append("TICK")
    round_body(c, first=True)
    if rounds > 1:
        body = stim.Circuit()
        round_body(body, first=False)
        c.append(stim.CircuitRepeatBlock(rounds - 1, body))

    # final data measurement and the detectors / observables it closes
    c.append("M" if z_basis else "MX", [ldat(i) for i in range(h)] + [rdat(i) for i in range(h)])
    c.append("SHIFT_COORDS", [], [0, 0, 1])
    pcm = code.hz if z_basis else code.hx
    logical = code.lz if z_basis else code.lx
    block = "zcheck" if z_basis else "xcheck"
    # data results are the last n records, preceded by the last ancilla round
    last_check = (lambda i: -2 * n + i) if z_basis else (lambda i: -n - h + i)
    for i, row in enumerate(pcm):
        recs = [stim.target_rec(-n + j) for j in np.nonzero(row)[0]]
        recs.append(stim.target_rec(last_check(i)))
        x, y = code.block_xy(i, block)
        c.append("DETECTOR", recs, [x, y, 0])
    for i, row in enumerate(logical):
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-n + j) for j in np.nonzero(row)[0]], i)
    return c
