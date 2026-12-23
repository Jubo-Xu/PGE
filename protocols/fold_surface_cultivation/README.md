# fold_surface_cultivation

Fold-transversal surface-code cultivation (Sahay, Tsai, Chang, Su, Smith,
Singh, Puri, "Fold-transversal surface code cultivation", arXiv:2509.05212):
inject into a small unrotated surface code, measure the fold-transversal
Hadamard with a GHZ ancilla (two checks at fault distance 3, four at 5), grow
unitarily, run stabilizer rounds, grow again.  A second cultivation protocol
beside `magic_state_cultivation`, used for the case-B comparison (PGE in
place of the protocol's direct postselection).

This protocol is an **import**, not a generator.  `circuits/` holds the two
circuits released with Mehta, Menon, Zhou, Lukin, Bonilla Ataides, "The
practical cost of magic state cultivation" (arXiv:2610.06828),
[rohanmehtagithub/MSC-data](https://github.com/rohanmehtagithub/MSC-data)
at commit `0db416a`, licence CC-BY-4.0 (`circuits/LICENSE`): the fault
distance 3 circuit of the Sahay repository and the authors' reconstruction
of the fault distance 5 circuit, uniform depolarizing noise at p = 0.001
already inserted, with the final transversal readout.  The Sahay repository
([kaavyas99/MSC_foldedH](https://github.com/kaavyas99/MSC_foldedH)) has a
generator for fault distance 3 only and no licence, so nothing of it is
copied here.

```
generate.py --f 3|5 [--p 0.001] [--name] [--out-dir] [--no-dem]
postselect.py <stim> <dem> --out <dir>     mask `protocol` (26 / 78 detectors)
stim_circuit/fold_f3p0.001.stim            325 detectors, 4633 faults, 8 rounds
stim_circuit/fold_f5p0.001.stim            881 detectors, 15151 faults, 16 rounds
```

`generate.py` rewrites the detector coordinates: the source leaves the
injection and logical-check detectors without coordinates (their
postselection marker), and the streaming round of a detector is the rank of
its time coordinate, so every measurement batch is relabelled as a dense
integer round in measurement order (coordinate rounds in time order, the
coordinate-less batches slotted in where they are measured).  Coordinate-less
detectors get `(-1, -1, round, 1)`; others keep x, y and their flag.  The
fault list of the DEM is unchanged.  Rounds must stay integers: the round
rule truncates fractional times.

Postselection: a detector is `protocol`-masked when its fourth coordinate is
positive (the Sahay gap-sampler rule).  No derived DEM: the escape stage of
this protocol post-selects on a decoder gap, not on detectors, and the
authors' compressed-detector matching DEM is not ported, so pymatching is not
available on these instances.  Case B needs none of that.

Reference numbers from MSC-data (`data/figure 3`, `figure 4`) at p = 0.001:
fault distance 3, after the protocol's own postselection, 66.7 % of shots
kept and logical error rate 4.1e-3 under matching with no gap postselection.
