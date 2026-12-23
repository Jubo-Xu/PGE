#!/usr/bin/env bash
# check_bundle.sh - run a bundle's behavioural simulation with Verilator before it goes
# to the Vivado host: same sources (src/, top/pge_top.sv, sim/tb_PGE_batch.sv with
# PGE_SYNTH_TOP), parameters, period and shot count as sim_behav.sh.
#
# Usage: check_bundle.sh <bundle dir> [--build-dir DIR]
# Writes runs/check_verilator/{shots.csv,summary.json}; exit 1 on FAIL.  Needs verilator.
set -euo pipefail
BUNDLE="$(readlink -f "${1:?usage: check_bundle.sh <bundle dir> [--build-dir DIR]}")"; shift
BUILD=""
while [ $# -gt 0 ]; do case "$1" in --build-dir) BUILD="$2"; shift 2 ;; *) echo "unknown option $1" >&2; exit 2 ;; esac; done
# testbench generics and run settings, from sim_behav.sh
GEN=$(grep -o -- '-generic_top "[^"]*"' "$BUNDLE/sim_behav.sh" | sed 's/-generic_top "\([A-Z_0-9]*\)=\(.*\)"/\1=\2/')
PERIOD=$(grep -o 'period=[0-9]*' "$BUNDLE/sim_behav.sh" | head -1 | cut -d= -f2)
START=$(grep -o 'start=[0-9]*' "$BUNDLE/sim_behav.sh" | head -1 | cut -d= -f2)
GFLAGS=""
while IFS== read -r k v; do
    case "$k" in MEM_DIR|STREAM_DIR) GFLAGS="$GFLAGS -G$k='\"$v\"'" ;; *) GFLAGS="$GFLAGS -G$k=$v" ;; esac
done <<< "$GEN"
R="$BUNDLE/runs/check_verilator"; mkdir -p "$R"
KEEP=1
if [ -z "$BUILD" ]; then BUILD="$(mktemp -d "${TMPDIR:-/tmp}/check_bundle.XXXXXX")"; KEEP=0; trap 'rm -rf "$BUILD"' EXIT; fi
cd "$BUNDLE"
# shellcheck disable=SC2086
eval verilator --binary --timing -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-WIDTHTRUNC \
    -Wno-WIDTHEXPAND -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-MULTITOP -Wno-WIDTHCONCAT -DPGE_SYNTH_TOP \
    --top-module tb_PGE_batch -Mdir "\"$BUILD\"" -o sim src/*.sv top/pge_top.sv sim/tb_PGE_batch.sv $GFLAGS \
    2>&1 | sed 's/^/[verilator] /' || { echo "check_bundle: verilator failed" >&2; exit 1; }
cd "$R"; rm -f shots.csv summary.json
for f in "$BUNDLE"/mem/*.mem; do ln -sf "$f" .; done     # bare $readmemb names, as the sims
OUT="$("$BUILD/sim" +out=. +period="$PERIOD" +start="$START" +strict +quiet 2>&1)" || true
echo "$OUT" | grep -E "^shots|PASS|FAIL|%Error"
echo "$OUT" | grep -q "tb_PGE_batch: PASS" || { echo "check_bundle: FAIL"; exit 1; }
[ "$KEEP" = 1 ] && echo "build kept in $BUILD" || true
echo "check_bundle: ok -> $R"
