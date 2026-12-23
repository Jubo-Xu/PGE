"""pge.Model against the pge_jit golden model, table by table."""

from __future__ import annotations

import math

import numpy as np
import pytest

import pge

from conftest import small_dems, stored_dems


def _golden(dem, quant_py):
    from clustering_jit_hardware import ClusteringJITHardware
    from parity_matrix_construct_jit import ParityCheckMatricesJIT

    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    cl = ClusteringJITHardware(pcm, quant=quant_py)
    return pcm, cl


def _quant_pair(spec):
    from quantization_hardware import QuantConfig

    if spec is None:
        return None, QuantConfig.float64()
    return pge.Quant.fixed(*spec), QuantConfig.fixed(*spec)


QUANTS = [None, (4, 8, 16, 16), (4, 16, 16, 16), (3, 6, 8, 8)]


@pytest.mark.parametrize("path", stored_dems(), ids=lambda p: p.stem)
@pytest.mark.parametrize("spec", [None, (4, 8, 16, 16)], ids=["float", "q4.8.16.16"])
def test_model_matches_pge_jit(path, spec, stim):
    dem = stim.DetectorErrorModel.from_file(str(path))
    quant, quant_py = _quant_pair(spec)
    m = pge.load_model(dem, quant)
    pcm, cl = _golden(dem, quant_py)

    # Sizes and rounds.
    assert (m.n_det, m.n_obs, m.n_faults) == (pcm.H.shape[0], pcm.L.shape[0], pcm.H.shape[1])
    assert m.total_rounds == pcm.total_rounds
    np.testing.assert_array_equal(m.time_round, pcm.time_round)
    assert m.n_logical_check_nodes == pcm.n_logical_check_nodes
    s = pcm.stats
    assert (m.n_boundary, m.n_timelike, m.n_spacelike) == (s["n_boundary"], s["n_timelike"], s["n_spacelike"])

    # Faults: detector sets, observable bits, probabilities.
    ptr, det = m.fault_det_ptr, m.fault_det
    for j, ed in enumerate(pcm.error_data):
        assert sorted(ed["detectors"]) == det[ptr[j]:ptr[j + 1]].tolist()
        assert m.prob[j] == ed["prob"]
    np.testing.assert_array_equal(m.obs_mask, np.array(cl.L_col_bits, dtype=np.uint64))

    # Weights.
    np.testing.assert_array_equal(m.weight_raw, cl.weights_raw)
    if quant is None:
        np.testing.assert_array_equal(m.vw_key, np.array(cl.weights_cluster_vw, dtype=np.float64))
    else:
        np.testing.assert_array_equal(m.weight_gap_q, np.array(cl.weights_gap, dtype=np.int64))
        np.testing.assert_array_equal(m.vw_key, np.array(cl.weights_cluster_vw, dtype=np.float64))

    # Sorted adjacency rows and entry positions.
    cptr, cf = m.check_fault_ptr, m.check_fault
    assert m.n_det == len(cl.sorted_check_to_faults)
    for c, lst in enumerate(cl.sorted_check_to_faults):
        assert cf[cptr[c]:cptr[c + 1]].tolist() == lst
    eptr, ec, ep = m.entry_ptr, m.entry_check, m.entry_pos
    for j, pairs in enumerate(cl.entry_pos):
        got = list(zip(ec[eptr[j]:eptr[j + 1]].tolist(), ep[eptr[j]:eptr[j + 1]].tolist()))
        assert got == sorted(pairs)
    assert m.max_check_degree == max((len(l) for l in cl.sorted_check_to_faults), default=0)

    # Ready rounds and detectors by round.
    np.testing.assert_array_equal(m.ready_round, cl.ready_round)
    rptr, rd = m.round_det_ptr, m.round_det
    for r, dets in enumerate(cl.detectors_in_round):
        assert rd[rptr[r]:rptr[r + 1]].tolist() == dets


@pytest.mark.parametrize("path", small_dems(), ids=lambda p: p.stem)
@pytest.mark.parametrize("spec", QUANTS[1:], ids=lambda q: "q" + ".".join(map(str, q)))
def test_quantised_weights_every_width(path, spec, stim):
    dem = stim.DetectorErrorModel.from_file(str(path))
    quant, quant_py = _quant_pair(spec)
    m = pge.load_model(dem, quant)
    _, cl = _golden(dem, quant_py)
    np.testing.assert_array_equal(m.weight_gap_q, np.array(cl.weights_gap, dtype=np.int64))
    np.testing.assert_array_equal(m.vw_key, np.array(cl.weights_cluster_vw, dtype=np.float64))
    cptr, cf = m.check_fault_ptr, m.check_fault
    for c, lst in enumerate(cl.sorted_check_to_faults):
        assert cf[cptr[c]:cptr[c + 1]].tolist() == lst


def test_quant_rules_match_python():
    from quantization_hardware import QuantConfig

    q = pge.Quant.fixed(4, 8, 16, 16)
    qp = QuantConfig.fixed(4, 8, 16, 16)
    values = [0.0, 0.03124, 0.03125, 0.09375, 1.0, 6.9, 15.9, 15.94, 16.0, 100.0, -1.0, math.inf]
    for w in values:
        assert q.quantize_weight(w) == qp.quantize_weight(w), w
        assert q.quantize_gap_threshold(abs(w) if math.isfinite(w) else 1e9) == \
            qp.quantize_gap_threshold(abs(w) if math.isfinite(w) else 1e9)
    for a in (0, 5, 255, 254, 65534, 65535):
        for b in (0, 1, 254, 255, 65534, 65535):
            assert q.gap_add(a, b) == qp.gap_add(a, b)
            assert q.vw_add(a, b) == qp.vw_add(a, b)
    for w in (0, 1, 254, 255):
        assert q.weight_to_gap(w) == qp.weight_to_gap(w)
        assert q.weight_to_vw(w) == qp.weight_to_vw(w)
        assert q.weight_to_float(w) == qp.weight_to_float(w)
    # Half-to-even rounding, as Python's round().
    assert q.quantize_weight(0.03125) == 0 and q.quantize_weight(0.09375) == 2
    assert repr(pge.Quant.float64()) == "Quant(float64)"
    with pytest.raises(ValueError):
        pge.Quant.fixed(4, 8, 6)


def test_ones_weights_and_decompose(stim):
    path = [p for p in small_dems() if p.stem == "surface_d3r3p0.001"][0]
    dem = stim.DetectorErrorModel.from_file(str(path))
    from clustering_jit_hardware import ClusteringJITHardware
    from parity_matrix_construct_jit import ParityCheckMatricesJIT

    m = pge.load_model(dem, cluster_weights="ones")
    pcm = ParityCheckMatricesJIT.from_DEM(dem)
    cl = ClusteringJITHardware(pcm)
    cl.configure_clustering_weights("ones")
    cptr, cf = m.check_fault_ptr, m.check_fault
    for c, lst in enumerate(cl.sorted_check_to_faults):
        assert cf[cptr[c]:cptr[c + 1]].tolist() == lst

    # Decomposed DEM: one fault per ^ piece, same counts as the golden model.
    ddem = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3,
                                  after_clifford_depolarization=1e-3).detector_error_model(decompose_errors=True)
    md = pge.load_model(ddem, decompose=True)
    pcmd = ParityCheckMatricesJIT.from_DEM(ddem, decompose=True)
    assert md.n_faults == pcmd.H.shape[1] > pge.load_model(ddem).n_faults
    ptr, det = md.fault_det_ptr, md.fault_det
    for j, ed in enumerate(pcmd.error_data):
        assert sorted(ed["detectors"]) == det[ptr[j]:ptr[j + 1]].tolist()


def test_inputs_and_errors(stim):
    path = small_dems()[0]
    text = path.read_text()
    a = pge.load_model(path)
    b = pge.load_model(text)
    c = pge.load_model(stim.DetectorErrorModel.from_file(str(path)))
    for m in (b, c):
        np.testing.assert_array_equal(a.check_fault, m.check_fault)
        np.testing.assert_array_equal(a.weight_raw, m.weight_raw)
    with pytest.raises(ValueError, match="flatten"):
        pge.load_model("repeat 2 {\n error(0.1) D0\n}\n")
    with pytest.raises(ValueError, match="cluster_weights"):
        pge.load_model(path, cluster_weights="twos")
    with pytest.raises(TypeError):
        pge.load_model(3)
    # A repeat block given as a stim object is flattened for the caller.
    rep = stim.DetectorErrorModel("repeat 2 {\n error(0.1) D0 D1\n shift_detectors 1\n}\n")
    m = pge.load_model(rep)
    assert m.n_faults == 2 and m.n_det == 3
    # Same shift handled by the parser itself when it is already explicit.
    m2 = pge.load_model("error(0.1) D0 D1\nshift_detectors 1\nerror(0.1) D0 D1\n")
    np.testing.assert_array_equal(m.fault_det, m2.fault_det)
