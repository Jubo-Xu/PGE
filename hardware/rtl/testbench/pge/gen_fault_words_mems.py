#!/usr/bin/env python3
"""gen_fault_words_mems.py - synthetic fault tables for tb_FaultWords.

Writes fw_checks.mem, fw_positions.mem, fw_info.mem: N_FAULT=20 words, the
formulas of the SystemC test: checks = 3f+1, positions = 5f+2, info = 7f+3,
masked to width (CHECKS_BITS=14, POSITIONS_BITS=9, INFO_BITS=6).  Deterministic.
"""
NF, CB, PB, IB = 20, 14, 9, 6


def write(name, fn, width):
    with open(name, "w") as fh:
        for f in range(NF):
            fh.write(format(fn(f) & ((1 << width) - 1), f"0{width}b") + "\n")


write("fw_checks.mem",    lambda f: 3 * f + 1, CB)
write("fw_positions.mem", lambda f: 5 * f + 2, PB)
write("fw_info.mem",      lambda f: 7 * f + 3, IB)
print("ok")
