"""Shared helpers for the protocol generators.

Every ``protocols/<protocol>/generate.py`` builds an *ideal* stim circuit and
then goes through the functions here, so all protocols share one noise
definition (the cultivation package's ``gen.NoiseModel``), one DEM
construction (the same call the hardware compiler makes) and one file layout:

    protocols/<protocol>/stim_circuit/<name>.stim   flattened noisy circuit
    protocols/<protocol>/stim_dem/<name>.dem        its flattened DEM
"""

from __future__ import annotations

import pathlib
import sys

import stim

PROTOCOLS_DIR = pathlib.Path(__file__).resolve().parent
CULTIV_SRC = PROTOCOLS_DIR / "magic_state_cultivation" / "upstream" / "src"

NOISE_MODELS = ("uniform-depolarizing", "circuit-level-SI1000")


def _import_gen():
    if not (CULTIV_SRC / "gen").exists():
        raise SystemExit(
            f"cultivation package not found at {CULTIV_SRC}; run "
            "`git submodule update --init` and ./setup_local.sh first"
        )
    if str(CULTIV_SRC) not in sys.path:
        sys.path.append(str(CULTIV_SRC))
    import gen  # noqa: E402  (the upstream package, not a module of ours)
    return gen


def add_noise(ideal: stim.Circuit, noise: str, p: float) -> stim.Circuit:
    """Apply one of the shared noise models to an ideal circuit (the calls of
    ``circuit_generator.py``).  SI1000 only defines Z-basis reset / measurement noise,
    so the circuit is first transpiled to the CZ gateset, as upstream does."""
    gen = _import_gen()
    if noise == "uniform-depolarizing":
        model = gen.NoiseModel.uniform_depolarizing(p)
    elif noise == "circuit-level-SI1000":
        ideal = gen.transpile_to_z_basis_interaction_circuit(ideal)
        model = gen.NoiseModel.si1000(p)
    else:
        raise ValueError(f"unknown noise model {noise!r}; expected one of {NOISE_MODELS}")
    return model.noisy_circuit_skipping_mpp_boundaries(ideal)


def make_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Flattened hyperedge DEM (no decomposition), as the hardware compiler's ``load_dem``."""
    dem = circuit.detector_error_model(
        flatten_loops=True, ignore_decomposition_failures=True)
    return dem.flattened()


def fmt_p(p: float) -> str:
    """``0.001 -> 'p0.001'`` (matches the existing instance names)."""
    return f"p{p:g}"


def write_instance(circuit: stim.Circuit, name: str, proto_dir: pathlib.Path,
                   dem: bool = True) -> tuple[pathlib.Path, pathlib.Path | None]:
    """Write ``<proto_dir>/stim_circuit/<name>.stim`` (flattened) and its DEM."""
    proto_dir = pathlib.Path(proto_dir)
    flat = circuit.flattened()
    circ_path = proto_dir / "stim_circuit" / f"{name}.stim"
    circ_path.parent.mkdir(parents=True, exist_ok=True)
    flat.to_file(str(circ_path))
    dem_path = None
    if dem:
        dem_path = proto_dir / "stim_dem" / f"{name}.dem"
        dem_path.parent.mkdir(parents=True, exist_ok=True)
        make_dem(flat).to_file(str(dem_path))
    return circ_path, dem_path


def report(circuit: stim.Circuit, circ_path, dem_path) -> None:
    flat = circuit.flattened()
    print(f"wrote {circ_path}")
    print(f"  qubits {flat.num_qubits}  detectors {flat.num_detectors}  "
          f"observables {flat.num_observables}  ticks {flat.num_ticks}")
    if dem_path is not None:
        d = stim.DetectorErrorModel.from_file(str(dem_path))
        print(f"wrote {dem_path}")
        print(f"  faults {sum(1 for i in d if i.type == 'error')}")
