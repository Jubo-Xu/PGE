# PGE emulator (SystemC)

Cycle-accurate SystemC model of every PGE hardware block; the RTL in `../rtl`
is its 1:1 port (same parameters, ports and latencies) and both run the same
vectors from `../verification/pge`.  Build, test and the batch tool: see
[`../README.md`](../README.md).

```
include/lib, src/lib    BankedRAM, RegFileRAM, RegFileROM, SyncROM, memfile loader
include/pge, src/pge    RREF datapath (rref/), grow block, GapCheck, PGE top
tests/                  one ctest per block; vector-driven grow / pge / scan / rref_engine tests
tools/pge_batch.cpp     shot stream at an arrival schedule -> per-shot latency and deadlines
```
