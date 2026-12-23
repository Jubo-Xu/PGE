"""test_ref_scan.py - the reference scan (compiler tables, latched boundary,
m single-minimum sweeps, winners excluded by position) selects what the golden
model selects, at every grow step of every sampled shot.

Run from the basic_quantum env:
    python -m pytest hardware/verification/pge/test_ref_scan.py
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pytest
import stim

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
_PGE = os.path.join(_REPO, "hardware", "compiler", "pge")
for p in (_HERE, _PGE, os.path.join(_REPO, "algorithms", "pge_jit")):
    if p not in sys.path:
        sys.path.insert(0, p)

from config import QuantSpec                                          # noqa: E402
from grow_tables import (build_available_images, build_check_entries,  # noqa: E402
                         build_fault_tables, quant_config)
from parser import parse                                              # noqa: E402
from partition import partition                                       # noqa: E402
from validate import build_relabelled_pcm, permute_syndrome           # noqa: E402
from clustering_jit_global_hardware import ClusteringJITGlobalHardware  # noqa: E402
from drivers.sync import run_sync                                     # noqa: E402
from ref_scan import scan                                             # noqa: E402

_PROTOCOLS = os.path.join(_REPO, "protocols")
_PROTO_DIR = {"surface": "surface_code_memory", "bb": "bb_code_memory",
              "cultivation": "magic_state_cultivation"}


def _dem(name):
    """Stored instance <name> under protocols/<protocol>/stim_dem/."""
    return os.path.join(_PROTOCOLS, _PROTO_DIR[name.split("_")[0]], "stim_dem", name)
_QUANT = QuantSpec(frac_bits=4, weight_bits=16, gap_bits=16, vw_bits=16)


class Checked(ClusteringJITGlobalHardware):
    """Golden model that, after every candidate selection, re-selects with
    the reference scan from the hardware's view of the same state and
    asserts the same faults in the same order."""

    def __init__(self, pcm, quant, entries, ft, part):
        super().__init__(pcm, quant=quant)
        self._entries, self._ft, self._part = entries, ft, part
        self.n_steps_checked = 0

    def _select_candidates(self, cl):
        selected = super()._select_candidates(cl)

        cluster_checks = 0
        for c in cl.check_nodes:
            cluster_checks |= 1 << c
        has_available = 0
        for pi, word in enumerate(self.avail_mask):
            if word:
                has_available |= 1 << pi

        winners = scan(self._entries, self._ft, self.quant, self._part,
                       self.bits_per_step, cluster_checks, has_available,
                       self.dp, self.avail_mask)
        got = [(w.vw, w.fault) for w in winners]
        assert got == selected, (
            f"cluster {cl.cluster_id} step {self.n_grow_one_step}: "
            f"reference {got} vs golden {selected}")
        self.n_steps_checked += 1
        return selected


@pytest.mark.parametrize("dem,banks,shots", [
    ("surface_d5r5p0.001.dem", 8, 40),
    ("bb_n72d6r6p0.001.dem", 16, 20),
])
@pytest.mark.parametrize("bps", [1, 4])
def test_reference_scan_matches_golden(dem, banks, shots, bps):
    circuit = _dem(dem)
    parsed = parse(circuit)
    part = partition(parsed.fault_to_checks, parsed.n_det, banks,
                     time_limit_s=120.0)
    quant = quant_config(_QUANT)
    entries = build_check_entries(parsed, part, quant)
    images = build_available_images(entries)
    ft = build_fault_tables(parsed, part, entries)
    pcm = build_relabelled_pcm(parsed, part.relabel, part.width)

    model = Checked(pcm, quant, entries, ft, part)
    # The hardware's per-shot reset image is the model's.
    model.begin_shot(bits_per_step=bps)
    assert model.avail_mask == images.available

    dets = stim.DetectorErrorModel.from_file(circuit).compile_sampler(
        seed=7).sample(shots=shots, bit_packed=False)[0]
    s_pi = permute_syndrome(np.asarray(dets, np.uint8), part.relabel,
                            part.width)
    for i in range(shots):
        run_sync(model, s_pi[i], over_grow_step=5, bits_per_step=bps)
    assert model.n_steps_checked > 0
