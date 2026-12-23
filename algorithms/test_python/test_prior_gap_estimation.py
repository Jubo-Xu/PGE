"""
test_prior_gap_estimation.py - tests for PriorGapEstimator's DEM rewriting.

Layer 1: obs_det_type='single' reproduces the upstream desaturation gap_dem
string for string.  Layer 2: structural checks of obs_det_type='per_obs'
against the clipped DEM (obs_det_type=None).  CASES = six cultivation
circuits (label, raw_dem, task) built once at import.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / 'protocols' / 'magic_state_cultivation' / 'upstream' / 'src'))

import pytest
import sinter
import stim

import cultiv
import gen
from cultiv._decoding._desaturation_sampler import DesaturationSampler
from prior_gap_estimation import PriorGapEstimator


def _make_case(
    dcolor: int,
    dsurface: int,
    r_growing: int,
    r_end: int,
    basis: str = 'Y',
    inject_style: str = 'unitary',
    noise: float = 1e-3,
) -> tuple[str, stim.DetectorErrorModel, sinter.Task]:
    """Noisy cultivation circuit -> (label, raw undecomposed DEM, sinter.Task)."""
    label = f'd{dcolor}_s{dsurface}_rg{r_growing}_re{r_end}_{basis}'
    ideal = cultiv.make_end2end_cultivation_circuit(
        dcolor=dcolor,
        dsurface=dsurface,
        basis=basis,
        r_growing=r_growing,
        r_end=r_end,
        inject_style=inject_style,
    )
    noisy = gen.NoiseModel.uniform_depolarizing(noise).noisy_circuit_skipping_mpp_boundaries(ideal)
    raw_dem = noisy.detector_error_model()
    task = sinter.Task(circuit=noisy, detector_error_model=raw_dem)
    return label, raw_dem, task


CASES: list[tuple[str, stim.DetectorErrorModel, sinter.Task]] = [
    _make_case(dcolor=3, dsurface=7,  r_growing=2, r_end=1),
    _make_case(dcolor=3, dsurface=7,  r_growing=3, r_end=0),
    _make_case(dcolor=3, dsurface=7,  r_growing=4, r_end=1),
    _make_case(dcolor=5, dsurface=11, r_growing=2, r_end=1),
    _make_case(dcolor=5, dsurface=11, r_growing=4, r_end=0),
    _make_case(dcolor=5, dsurface=11, r_growing=6, r_end=1),
]
CASE_IDS = [c[0] for c in CASES]


class TestMatchesDesaturation:
    """obs_det_type='single' must equal the upstream desaturation gap_dem."""

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_dem_string_identical_to_gap_dem(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """DEM text identical to gap_dem."""
        expected = DesaturationSampler().compiled_sampler_for_task(task).gap_dem
        got = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='single').dem
        assert str(got) == str(expected), (
            f'[{label}] DEM mismatch.\n'
            f'--- expected (desaturation) ---\n{expected}\n'
            f'--- got (PriorGapEstimator) ---\n{got}\n'
        )

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_num_detectors_matches(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """Detector count must match."""
        expected_ndets = DesaturationSampler().compiled_sampler_for_task(task).gap_dem.num_detectors
        got_ndets = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='single').dem.num_detectors
        assert got_ndets == expected_ndets, (
            f'[{label}] detector count: expected {expected_ndets}, got {got_ndets}'
        )

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_static_call_equals_instance_dem(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """Static modify_dem_as_desaturation == .dem of a from_desaturation instance."""
        via_static = PriorGapEstimator.modify_dem_as_desaturation(raw_dem, obs_det_type='single')
        via_instance = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='single').dem
        assert str(via_static) == str(via_instance), f'[{label}] static vs instance mismatch'


def _count_distinct_obs_ids(dem: stim.DetectorErrorModel) -> int:
    """Number of distinct observable indices in the DEM."""
    obs_ids: set[int] = set()
    for inst in dem:
        if inst.type == 'error':
            for t in inst.targets_copy():
                if t.is_logical_observable_id():
                    obs_ids.add(t.val)
    return len(obs_ids)


class TestPerObsAugmentation:
    """Structural invariants of obs_det_type='per_obs' relative to the clipped DEM (None)."""

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_2a_per_obs_has_more_detectors(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """per_obs has strictly more detectors than None."""
        base = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type=None).dem
        augmented = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='per_obs').dem
        assert augmented.num_detectors > base.num_detectors, (
            f'[{label}] per_obs should add detectors but got same count: '
            f'{augmented.num_detectors}'
        )

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_2b_extra_detectors_equal_distinct_observables(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """One added detector per distinct observable."""
        base = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type=None).dem
        augmented = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='per_obs').dem
        n_extra = augmented.num_detectors - base.num_detectors
        n_obs = _count_distinct_obs_ids(raw_dem)
        assert n_extra == n_obs, (
            f'[{label}] expected {n_obs} extra detectors (one per observable), '
            f'got {n_extra}'
        )

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_2c_logical_errors_have_check_node_inserted(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """Every L_ target gets a new-range detector target inserted right before it; other targets unchanged."""
        base = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type=None).dem
        augmented = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='per_obs').dem

        base_errors = [inst for inst in base if inst.type == 'error']
        aug_errors  = [inst for inst in augmented if inst.type == 'error']
        assert len(base_errors) == len(aug_errors), (
            f'[{label}] error instruction count changed: '
            f'{len(base_errors)} → {len(aug_errors)}'
        )

        logical_det_range = range(base.num_detectors, augmented.num_detectors)

        for idx, (b_inst, a_inst) in enumerate(zip(base_errors, aug_errors)):
            b_targets = b_inst.targets_copy()
            a_targets = a_inst.targets_copy()

            a_pos = 0
            for b_t in b_targets:
                assert a_pos < len(a_targets), (
                    f'[{label}] instruction {idx}: ran out of augmented targets'
                )
                if b_t.is_logical_observable_id():
                    inserted = a_targets[a_pos]
                    assert inserted.is_relative_detector_id(), (
                        f'[{label}] instruction {idx}: expected detector before L_{b_t.val}, '
                        f'got {inserted}'
                    )
                    assert inserted.val in logical_det_range, (
                        f'[{label}] instruction {idx}: inserted detector {inserted.val} '
                        f'not in logical-check-node range {list(logical_det_range)}'
                    )
                    a_pos += 1
                assert a_targets[a_pos] == b_t, (
                    f'[{label}] instruction {idx}: target mismatch at position {a_pos}: '
                    f'expected {b_t}, got {a_targets[a_pos]}'
                )
                a_pos += 1

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_2d_non_logical_errors_unchanged(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """Errors without L_ targets are identical in both DEMs."""
        base = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type=None).dem
        augmented = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='per_obs').dem

        base_errors = [inst for inst in base if inst.type == 'error']
        aug_errors  = [inst for inst in augmented if inst.type == 'error']

        for idx, (b_inst, a_inst) in enumerate(zip(base_errors, aug_errors)):
            has_logical = any(t.is_logical_observable_id() for t in b_inst.targets_copy())
            if not has_logical:
                assert str(b_inst) == str(a_inst), (
                    f'[{label}] instruction {idx}: non-logical error changed by per_obs.\n'
                    f'  base:      {b_inst}\n'
                    f'  augmented: {a_inst}'
                )

    @pytest.mark.parametrize('label,raw_dem,task', CASES, ids=CASE_IDS)
    def test_2e_non_error_instructions_preserved(
        self,
        label: str,
        raw_dem: stim.DetectorErrorModel,
        task: sinter.Task,
    ) -> None:
        """Non-error instructions are preserved in order; per_obs only prepends detector declarations."""
        base = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type=None).dem
        augmented = PriorGapEstimator.from_desaturation(raw_dem, obs_det_type='per_obs').dem

        base_non_errors = [str(inst) for inst in base if inst.type != 'error']
        aug_non_errors  = [str(inst) for inst in augmented if inst.type != 'error']

        n_extra =augmented.num_detectors - base.num_detectors
        assert aug_non_errors[n_extra:] == base_non_errors, (
            f'[{label}] non-error instructions do not match after skipping '
            f'{n_extra} prepended logical-check-node detectors.\n'
            f'  base:      {base_non_errors}\n'
            f'  augmented: {aug_non_errors[n_extra:]}'
        )
