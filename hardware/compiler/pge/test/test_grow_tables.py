"""test_grow_tables.py - the compiler's grow tables equal the golden model's
(ClusteringJITHardware sorted per-check fault lists and position index, in
relabelled space), and the serializer writes them back readably.

Run from the basic_quantum env (CP-SAT):
    python -m pytest hardware/compiler/pge/test
"""
from __future__ import annotations

import os
import sys

import pytest

_PGE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PGE not in sys.path:
    sys.path.insert(0, _PGE)

from config import QuantSpec                                  # noqa: E402
from grow_tables import build_check_entries, quant_config    # noqa: E402
from parser import parse                                      # noqa: E402
from partition import partition                               # noqa: E402
from validate import build_relabelled_pcm                     # noqa: E402
from clustering_jit_hardware import ClusteringJITHardware    # noqa: E402  (pge_jit on sys.path via grow_tables)

_PROTOCOLS = os.path.join(os.path.abspath(os.path.join(_PGE, "..", "..", "..")), "protocols")
_PROTO_DIR = {"surface": "surface_code_memory", "bb": "bb_code_memory",
              "cultivation": "magic_state_cultivation"}


def _dem(name):
    """Stored instance <name> under protocols/<protocol>/stim_dem/."""
    return os.path.join(_PROTOCOLS, _PROTO_DIR[name.split("_")[0]], "stim_dem", name)
_QUANT = QuantSpec(frac_bits=4, weight_bits=16, gap_bits=16, vw_bits=16)


@pytest.fixture(scope="module",
                params=["surface_d5r5p0.001.dem", "bb_n72d6r6p0.001.dem"])
def case(request):
    parsed = parse(_dem(request.param))
    # bb needs 16 banks, the surface code's full DEM 8.
    banks = 16 if parsed.max_fault_degree > 4 else 8
    part = partition(parsed.fault_to_checks, parsed.n_det, banks,
                     time_limit_s=120.0)
    quant = quant_config(_QUANT)
    entries = build_check_entries(parsed, part, quant)
    # The golden model in pi space, built the way validate.py builds it.
    pcm =build_relabelled_pcm(parsed, part.relabel, part.width)
    model = ClusteringJITHardware(pcm, quant=quant)
    return parsed, part, entries, model


def test_rows_match_golden_sorted_lists(case):
    parsed, part, entries, model = case
    assert len(entries.rows) == part.width
    for pi in range(part.width):
        assert entries.rows[pi] == model.sorted_check_to_faults[pi], pi


def test_stores_and_base_index_the_rows(case):
    parsed, part, entries, model = case
    for pi in range(part.width):
        b, lo = part.bank_of_index(pi), entries.base[pi]
        n = len(entries.rows[pi])
        assert entries.fault_id_store[b][lo:lo + n] == entries.rows[pi], pi
        assert entries.weight_store[b][lo:lo + n] == \
            [model.weights_gap[j] for j in entries.rows[pi]], pi
    assert sum(entries.bank_entries) == sum(len(r) for r in entries.rows)
    assert entries.max_degree == max(len(r) for r in entries.rows)
    assert entries.weight_bits == _QUANT.weight_bits


def test_positions_are_golden_entry_pos(case):
    parsed, part, entries, model = case
    for pi in range(part.width):
        for p, j in enumerate(entries.rows[pi]):
            assert (pi, p) in model.entry_pos[j], (pi, p, j)


def test_float_quant_rejected():
    with pytest.raises(ValueError):
        quant_config(QuantSpec())


def test_available_images(case):
    parsed, part, entries, model = case
    from grow_tables import build_available_images
    img = build_available_images(entries)
    assert img.max_degree == entries.max_degree
    for pi, row in enumerate(entries.rows):
        word = img.available[pi]
        assert word.bit_count() == len(row), pi
        assert word >> entries.max_degree == 0, pi          # fits the word width
        assert word == (1 << len(row)) - 1, pi              # low bits, contiguous
        assert ((img.has_available >> pi) & 1) == (1 if row else 0), pi
    assert img.has_available >> part.width == 0
    # The golden model's own per-shot reset is the same word per check.
    model.begin_shot()
    assert img.available == model.avail_mask


def test_fault_tables(case):
    parsed, part, entries, model = case
    from grow_tables import build_fault_tables
    from serializer import pack_fault_to_checks
    ft = build_fault_tables(parsed, part, entries)
    assert ft.n_obs == parsed.n_obs and ft.total_rounds == parsed.total_rounds

    # Slot i of the packed fault_to_checks word must be checks_pi[j][i].
    words, spec = pack_fault_to_checks(parsed, part)
    for j, w in enumerate(words):
        for i, pi in enumerate(ft.checks_pi[j]):
            slot = (w >> (i * spec["slot_bits"])) & ((1 << spec["slot_bits"]) - 1)
            assert slot & 1, (j, i)
            assert slot >> spec["index_bit_pos"] == pi, (j, i)
        assert len(ft.positions[j]) == len(ft.checks_pi[j])

    for j in range(parsed.n_fault):
        # positions == the golden model's reverse index, and each holds fault j
        assert set(zip(ft.checks_pi[j], ft.positions[j])) == set(model.entry_pos[j]), j
        for pi, p in zip(ft.checks_pi[j], ft.positions[j]):
            b = part.bank_of_index(pi)
            assert entries.fault_id_store[b][entries.base[pi] + p] == j, (j, pi, p)
        assert ft.ready_round[j] == int(model.ready_round[j]), j
        assert ft.L_bits[j] == model.L_col_bits[j], j


def test_pack_check_stores(case):
    parsed, part, entries, model = case
    from serializer import pack_check_stores, verify_check_stores
    fault_ids, weights, spec = pack_check_stores(entries, parsed.n_fault)
    verify_check_stores(fault_ids, weights, spec, entries, part)
    assert spec["banks"] == part.banks
    assert spec["bank_depth"] == entries.bank_entries
    assert (1 << spec["fault_id_bits"]) > max(max(s) for s in fault_ids if s)
    assert spec["weight_bits"] == entries.weight_bits
    # A corrupted word must be caught by verify.
    bad = [list(s) for s in fault_ids]
    b = next(i for i, s in enumerate(bad) if s)
    bad[b][0] ^= 1
    with pytest.raises(AssertionError):
        verify_check_stores(bad, weights, spec, entries, part)


def test_pack_check_tables(case):
    parsed, part, entries, model = case
    from grow_tables import build_available_images
    from serializer import pack_check_stores, pack_check_tables, verify_check_tables
    images = build_available_images(entries)
    _, _, stores_spec = pack_check_stores(entries, parsed.n_fault)
    tables = pack_check_tables(entries, images, part, stores_spec["address_bits"])
    verify_check_tables(tables, entries, stores_spec, part)
    assert set(tables) == {"base", "available", "has_available"}
    assert tables["base"]["spec"]["word_bits"] == stores_spec["address_bits"]
    assert tables["available"]["spec"]["word_bits"] == entries.max_degree
    assert tables["has_available"]["spec"]["word_bits"] == part.width
    assert tables["base"]["spec"]["addressing"]["bank_bits"] == part.banks.bit_length() - 1
    # verify must catch a base past its bank and a lost available bit.
    import copy
    bad = copy.deepcopy(tables)
    pi = next(i for i, r in enumerate(entries.rows) if r)
    bad["base"]["words"][pi] = stores_spec["bank_depth"][part.bank_of_index(pi)]
    with pytest.raises(AssertionError):
        verify_check_tables(bad, entries, stores_spec, part)
    bad = copy.deepcopy(tables)
    bad["available"]["words"][pi] >>= 1
    with pytest.raises(AssertionError):
        verify_check_tables(bad, entries, stores_spec, part)


def test_pack_fault_tables(case):
    parsed, part, entries, model = case
    from grow_tables import build_fault_tables
    from serializer import pack_fault_to_checks, pack_fault_tables, verify_fault_tables
    ft = build_fault_tables(parsed, part, entries)
    _, f2c_spec = pack_fault_to_checks(parsed, part)
    tables = pack_fault_tables(ft, f2c_spec, entries.max_degree)
    verify_fault_tables(tables, ft, entries, part)
    ps = tables["fault_positions"]["spec"]
    assert ps["slots"] == f2c_spec["slots"]
    assert (1 << ps["slot_bits"]) > max(max(p) for p in ft.positions if p)
    isp = tables["fault_info"]["spec"]
    assert isp["L_bits"] == parsed.n_obs
    assert (1 << isp["round_bits"]) > max(ft.ready_round)
    # verify must catch a position pointing at another fault and a wrong round.
    import copy
    bad = copy.deepcopy(tables)
    j = next(i for i, p in enumerate(ft.positions) if p)
    bad["fault_positions"]["words"][j] ^= 1
    with pytest.raises(AssertionError):
        verify_fault_tables(bad, ft, entries, part)
    bad = copy.deepcopy(tables)
    bad["fault_info"]["words"][j] ^= 1 << isp["round_bit_pos"]
    with pytest.raises(AssertionError):
        verify_fault_tables(bad, ft, entries, part)


# --------------------------------------------------------------------------- #
# end to end: Serializer.write -> files -> read back -> validator checks
# --------------------------------------------------------------------------- #
_CFG_Q16 = os.path.join(_PGE, "data", "config_b16_m4_q16.json")
_CFG_F64 = os.path.join(_PGE, "data", "config_b16_m4.json")


def _read_mem(path, fmt="bin"):
    base = {"bin": 2, "hex": 16}[fmt]
    with open(path) as f:
        return [int(tok, base) for tok in f.read().split()]


@pytest.mark.parametrize("dem", ["surface_d5r5p0.001.dem", "bb_n72d6r6p0.001.dem"])
def test_serializer_writes_grow_tables(tmp_path, dem):
    from dataclasses import replace
    from config import PGEConfig
    from serializer import Serializer
    from validate import check_manifest, load_artifact
    from grow_tables import build_available_images, build_fault_tables

    circuit = _dem(dem)
    parsed = parse(circuit)
    cfg = PGEConfig.from_json_file(_CFG_Q16)
    if parsed.max_fault_degree <= 4:
        cfg = replace(cfg, banks=8)
    part = partition(parsed.fault_to_checks, parsed.n_det, cfg.banks,
                     time_limit_s=120.0)
    root = Serializer(parsed, part, cfg).write(str(tmp_path), circuit, _CFG_Q16)

    # The content stage again, as the reference for the files.
    quant = quant_config(cfg.quant)
    entries = build_check_entries(parsed, part, quant)
    images = build_available_images(entries)
    ft = build_fault_tables(parsed, part, entries)

    mem = os.path.join(root, "mem")
    for b in range(part.banks):
        assert _read_mem(f"{mem}/fault_id_store/fault_id_store_bank{b:02d}.mem") \
            == entries.fault_id_store[b]
        assert _read_mem(f"{mem}/weight_store/weight_store_bank{b:02d}.mem") \
            == entries.weight_store[b]
        base_b = _read_mem(f"{mem}/base/base_bank{b:02d}.mem")
        avail_b = _read_mem(f"{mem}/available/available_bank{b:02d}.mem")
        assert len(base_b) == len(avail_b) == part.max_depth
        for o in range(part.max_depth):
            pi = o * part.banks + b
            assert base_b[o] == entries.base[pi], (b, o)
            assert avail_b[o] == images.available[pi], (b, o)
    assert _read_mem(f"{mem}/has_available/has_available.mem") == [images.has_available]
    info = _read_mem(f"{mem}/fault_info/fault_info.mem")
    assert len(info) == parsed.n_fault
    for j, w in enumerate(info):
        assert w & ((1 << parsed.n_obs) - 1) == ft.L_bits[j]
        assert w >> parsed.n_obs == ft.ready_round[j]
    pos = _read_mem(f"{mem}/fault_positions/fault_positions.mem")
    assert len(pos) == parsed.n_fault

    # The validator's own artifact checks still pass with the new memories.
    art = load_artifact(root)
    check_manifest(art)
    mems = art.manifest["memories"]
    assert art.manifest["grow_tables"] is True
    for name in ("fault_id_store", "weight_store", "base", "available",
                 "has_available", "fault_positions", "fault_info"):
        assert mems[name]["generated"], name
    assert mems["fault_id_store"]["depth"] == max(entries.bank_entries)


def test_serializer_float_config_unchanged(tmp_path):
    from dataclasses import replace
    from config import PGEConfig
    from serializer import Serializer
    from validate import check_manifest, load_artifact
    circuit = _dem("surface_d5r5p0.001.dem")
    parsed = parse(circuit)
    cfg = replace(PGEConfig.from_json_file(_CFG_F64), banks=8)
    part = partition(parsed.fault_to_checks, parsed.n_det, 8, time_limit_s=60.0)
    root = Serializer(parsed, part, cfg).write(str(tmp_path), circuit, _CFG_F64)
    art = load_artifact(root)
    check_manifest(art)
    assert art.manifest["grow_tables"] is False
    assert set(art.manifest["memories"]) == {"fault_to_checks", "M_T"}
    assert not os.path.exists(os.path.join(root, "mem", "base"))
