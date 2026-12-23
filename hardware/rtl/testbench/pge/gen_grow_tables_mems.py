#!/usr/bin/env python3
"""gen_grow_tables_mems.py - synthetic images for tb_GrowTables.

Writes gt_available_bank00..03.mem (D lines of DMAX bits, MSB first) and
gt_has_available.mem (one line of W bits), the formula of
emulator/tests/pge/test_grow_tables.cpp: bit p of row o of bank b set iff
(o*7 + p*3 + b) % 5 < 3; row 6 = bit 1 only; row 7 empty; has_available
bit k (k = o*B + b) = row non-zero.  Deterministic.
Geometry must match tb_GrowTables.sv: W=32, B=4, D=8, DMAX=5.
"""

W, B, D, DMAX = 32, 4, 8, 5


def image_row(b, o):
    if o == 6:
        return 1 << 1
    if o == 7:
        return 0
    w = 0
    for p in range(DMAX):
        if (o * 7 + p * 3 + b) % 5 < 3:
            w |= 1 << p
    return w


for b in range(B):
    with open(f"gt_available_bank{b:02d}.mem", "w") as fh:
        for o in range(D):
            fh.write(format(image_row(b, o), f"0{DMAX}b") + "\n")

ha = 0
for k in range(W):
    if image_row(k % B, k // B):
        ha |= 1 << k
with open("gt_has_available.mem", "w") as fh:
    fh.write(format(ha, f"0{W}b") + "\n")
print("has_available:", format(ha, f"0{W}b"))
