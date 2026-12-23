#!/usr/bin/env bash
# vsim.sh - compile and run one SystemVerilog testbench with Verilator, print its output.
#
# Usage: vsim.sh <tb.sv> <src.sv> [<src.sv> ...]   (top module = the tb's basename)
# Build artifacts go to a scratch dir, removed on exit.  Requires verilator on
# PATH (conda env basic_quantum).  Exits non-zero if the run prints "FAIL" or
# Verilator errors out.
set -euo pipefail

TB="${1:?usage: vsim.sh <tb.sv> <src.sv>...}"; shift
TOP="$(basename "$TB" .sv)"
BUILD="$(mktemp -d "${TMPDIR:-/tmp}/vsim.XXXXXX")"
trap 'rm -rf "$BUILD"' EXIT

verilator --binary --timing -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-WIDTHTRUNC -Wno-WIDTHEXPAND -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY \
    --top-module "$TOP" -Mdir "$BUILD" -o sim \
    "$TB" "$@" 2>&1 | sed 's/^/[verilator] /'

# `|| true`: $stop exits non-zero; under `set -e` the script would abort here and print nothing
OUT="$("$BUILD/sim" 2>&1)" || true
echo "$OUT"
# %Error covers $error / $fatal, which never reach the final PASS / FAIL line
echo "$OUT" | grep -qE "FAIL|%Error" && { echo "vsim: FAIL"; exit 1; } || true
echo "$OUT" | grep -q "PASS" || { echo "vsim: no PASS marker"; exit 1; }
