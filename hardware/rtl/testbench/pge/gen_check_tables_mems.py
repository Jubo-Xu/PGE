#!/usr/bin/env python3
"""gen_check_tables_mems.py - synthetic available image for tb_CheckTables.

Writes ct_available.mem (binary, one DMAX-bit word per line, MSB first), the
formula of emulator/tests/pge/test_check_tables.cpp: bit p of row o set iff
(o*7 + p*3) % 5 < 3; row 4 = bit 2 only; row 5 empty.  Deterministic.
Geometry must match tb_CheckTables.sv: DEPTH=6, DMAX=5.
"""

DEPTH, DMAX = 6, 5


def image_row(o):
    if o == 4:
        return 1 << 2
    if o == 5:
        return 0
    w = 0
    for p in range(DMAX):
        if (o * 7 + p * 3) % 5 < 3:
            w |= 1 << p
    return w


with open("ct_available.mem", "w") as fh:
    for o in range(DEPTH):
        fh.write(format(image_row(o), f"0{DMAX}b") + "\n")
print("rows:", [format(image_row(o), f"0{DMAX}b") for o in range(DEPTH)])
