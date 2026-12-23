#!/usr/bin/env python
"""Create an evaluation instance under experiments/data/<protocol>/<name>/.

    make_instance.py <protocol> [--force] -- <generator args>

Everything after the ``--`` separator (required) goes to
``protocols/<protocol>/generate.py``; the instance name is the generator's
output name (its ``--name`` still applies).
The protocol's ``postselect.py`` runs afterwards when it exists.

    make_instance.py bb_code_memory -- --code "[[72,12,6]]" --p 0.001
    make_instance.py surface_code_memory -- --d 3 --p 0.001
    make_instance.py magic_state_cultivation -- --d1 3 --d2 9 --p 0.001
"""

from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from lib import paths                 # noqa: E402
from lib.instance import Instance     # noqa: E402


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog=__doc__.split("\n\n", 1)[1])
    ap.add_argument("protocol", choices=sorted(
        p.name for p in paths.PROTOCOLS.iterdir() if (p / "generate.py").exists()))
    ap.add_argument("--data-root", type=pathlib.Path, default=paths.DATA)
    ap.add_argument("--force", action="store_true", help="overwrite an existing instance")
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        ap.error("generator arguments must follow a '--' separator")
    own, gen_args = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    a = ap.parse_args(own)
    inst = Instance.create(a.protocol, gen_args, data_root=a.data_root, force=a.force)
    d = inst.meta["dems"]["raw"]
    print(f"{inst.dir}: detectors {d['n_detectors']}  observables {d['n_observables']}  "
          f"faults {d['n_faults']}  rounds {d['total_rounds']}  dems {inst.dem_names}  "
          f"masks {inst.postselect.mask_names}")


if __name__ == "__main__":
    main()
