#!/usr/bin/env python3
"""gen_bank_candidate_mems.py - synthetic bank for tb_BankCandidate.

Writes bc_base.mem, bc_fault.mem, bc_weight.mem (binary, one word per line,
MSB first) and bc_degree.mem (per-check degree, the testbench's reference).
Deterministic.  Geometry must match tb_BankCandidate.sv: DEPTH=8, DMAX=12,
FID_W=10, W_W=8.  Check 3 has degree 0; about a quarter of the weights are the
infinity word.
"""
import random

DEPTH, DMAX, FID_W, W_W = 8, 12, 10, 8
W_INF = (1 << W_W) - 1
rng = random.Random(20261016)

degree, base, fault, weight = [], [], [], []
for o in range(DEPTH):
    d = 0 if o == 3 else rng.randrange(1, DMAX + 1)
    degree.append(d)
    base.append(len(fault))
    row = sorted((W_INF if rng.randrange(4) == 0 else rng.randrange(200),
                  rng.randrange(1000)) for _ in range(d))
    for w, f in row:
        weight.append(w)
        fault.append(f)

entries = len(fault)
addr_w = max(1, (entries - 1).bit_length())


def write(name, values, width):
    with open(name, "w") as fh:
        for v in values:
            fh.write(format(v, f"0{width}b") + "\n")


write("bc_base.mem", base, addr_w)
write("bc_fault.mem", fault, FID_W)
write("bc_weight.mem", weight, W_W)
write("bc_degree.mem", degree, 4)
print(f"entries={entries} addr_w={addr_w} degrees={degree}")
