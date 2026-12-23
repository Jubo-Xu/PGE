"""Build script of the pge package: compiles the C++ core as pge._core.

Install (editable, from the repo):
    pip install -e algorithms/ --no-build-isolation

Compiler flags: -O3 and -march=native by default.  Set PGE_PORTABLE=1 to
build a wheel that runs on any x86-64-v3 machine (AVX2) instead.  Set
PGE_DEBUG=1 for -O1 -g with assertions enabled.
"""

import os

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

# Paths are relative to this file: setuptools refuses absolute source paths.
os.chdir(os.path.dirname(os.path.abspath(__file__)))
CORE = os.path.join("pge", "_core")

sources = sorted(
    os.path.join(CORE, f) for f in os.listdir(CORE) if f.endswith(".cpp")
)

if os.environ.get("PGE_DEBUG"):
    opt = ["-O1", "-g"]
    defines = []
else:
    opt = ["-O3"]
    defines = [("NDEBUG", None)]
arch = "-march=x86-64-v3" if os.environ.get("PGE_PORTABLE") else "-march=native"

ext = Pybind11Extension(
    "pge._core",
    sources,
    include_dirs=[CORE],
    cxx_std=20,
    define_macros=defines,
    extra_compile_args=opt + [arch, "-fopenmp", "-Wall", "-Wextra"],
    extra_link_args=["-fopenmp"],
)

setup(ext_modules=[ext], cmdclass={"build_ext": build_ext})
