#!/usr/bin/env bash
# pge_batch.sh - build tb_PGE_batch with Verilator for one table set + shot stream
# and run it at an arrival schedule (RTL twin of emulator/tools/pge_batch, same
# CSV / JSON output).
#
# Usage: pge_batch.sh <table set dir> <stream dir> --out <dir> (--period N | --gaps g1,g2,...)
#                     [--shots N] [--over-grow K] [--bps m] [--strict] [--quiet]
#                     [--stage2-steps S]    RREF classify steps per cycle (default m)
#                     [--no-fifo-bypass]    RREF input FIFO stores every beat first
#                     [--late-verdict]      RREF verdict one cycle after the pivots
#                     [--seed-reg]          seeds from a register, from the cycle after the take
#                     [--build-dir DIR]     keep the Verilator build (reused for the same -G parameters)
#
# The -G list comes from scripts/pge_params.py (table set + stream manifests).
# Requires verilator (conda env basic_quantum) and python3 on PATH.  Exits
# non-zero if the testbench prints FAIL or Verilator errors out.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
RTL="$(cd "$HERE/.." && pwd)"

TABLES=""; STREAM=""; OUT=""; PERIOD=""; GAPS=""; SHOTS=""; OG=""; BPS=""; S2=""; NOBYP=0; LATE=0; SEEDREG=0; STRICT=0; QUIET=0; BUILD=""
POS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --out)       OUT="$2"; shift 2 ;;
        --period)    PERIOD="$2"; shift 2 ;;
        --gaps)      GAPS="$2"; shift 2 ;;
        --shots)     SHOTS="$2"; shift 2 ;;
        --over-grow) OG="$2"; shift 2 ;;
        --bps)       BPS="$2"; shift 2 ;;
        --stage2-steps) S2="$2"; shift 2 ;;
        --no-fifo-bypass) NOBYP=1; shift ;;
        --late-verdict) LATE=1; shift ;;
        --seed-reg) SEEDREG=1; shift ;;
        --strict)    STRICT=1; shift ;;
        --quiet)     QUIET=1; shift ;;
        --build-dir) BUILD="$2"; shift 2 ;;
        --*) echo "unknown option $1" >&2; exit 2 ;;
        *) POS+=("$1"); shift ;;
    esac
done
if [ ${#POS[@]} -ne 2 ] || [ -z "$OUT" ] || { [ -z "$PERIOD" ] && [ -z "$GAPS" ]; } || { [ -n "$PERIOD" ] && [ -n "$GAPS" ]; }; then
    echo "usage: pge_batch.sh <table set dir> <stream dir> --out <dir> (--period N | --gaps g1,...) [--shots N] [--over-grow K] [--bps m] [--stage2-steps S] [--strict] [--quiet] [--build-dir DIR]" >&2
    exit 2
fi
TABLES="$(readlink -f "${POS[0]}")"; STREAM="$(readlink -f "${POS[1]}")"
mkdir -p "$OUT"; OUT="$(readlink -f "$OUT")"

PARAM_ARGS=("$TABLES" --stream "$STREAM")
[ -n "$SHOTS" ] && PARAM_ARGS+=(--shots "$SHOTS")
[ -n "$OG" ]    && PARAM_ARGS+=(--over-grow "$OG")
[ -n "$BPS" ]   && PARAM_ARGS+=(--bps "$BPS")
GFLAGS="$(python3 "$HERE/pge_params.py" "${PARAM_ARGS[@]}")"
[ -n "$S2" ] && GFLAGS="$GFLAGS -GSTAGE2_STEPS=$S2"
[ "$NOBYP" = 1 ] && GFLAGS="$GFLAGS -GFIFO_BYPASS=0"
[ "$LATE" = 1 ] && GFLAGS="$GFLAGS -GLATE_VERDICT=1"
[ "$SEEDREG" = 1 ] && GFLAGS="$GFLAGS -GSEED_REG=1"
cd "$RTL"
SRC_HASH="$(cat testbench/pge/tb_PGE_batch.sv src/lib/*.sv src/pge/*.sv src/pge/rref/*.sv | sha256sum | cut -d' ' -f1)"
KEY="$SRC_HASH $GFLAGS"

# build (kept only with --build-dir; reused when sources and parameters are unchanged)
KEEP=1
if [ -z "$BUILD" ]; then
    BUILD="$(mktemp -d "${TMPDIR:-/tmp}/pge_batch.XXXXXX")"; KEEP=0
    trap 'rm -rf "$BUILD"' EXIT
fi
mkdir -p "$BUILD"
if [ ! -x "$BUILD/sim" ] || [ "$(cat "$BUILD/gflags.txt" 2>/dev/null)" != "$KEY" ]; then
    # shellcheck disable=SC2086
    rm -f "$BUILD/gflags.txt"
    eval verilator --binary --timing -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL -Wno-WIDTHTRUNC \
        -Wno-WIDTHEXPAND -Wno-UNUSEDPARAM -Wno-PINCONNECTEMPTY -Wno-MULTITOP -Wno-WIDTHCONCAT \
        --top-module tb_PGE_batch -Mdir "\"$BUILD\"" -o sim \
        testbench/pge/tb_PGE_batch.sv src/lib/*.sv src/pge/*.sv src/pge/rref/*.sv $GFLAGS \
        2>&1 | sed 's/^/[verilator] /' || { echo "pge_batch: verilator failed" >&2; exit 1; }
    echo "$KEY" > "$BUILD/gflags.txt"
fi

PLUS=("+out=$OUT")
[ -n "$PERIOD" ] && PLUS+=("+period=$PERIOD")
[ -n "$GAPS" ]   && PLUS+=("+gaps=$GAPS")
[ "$STRICT" = 1 ] && PLUS+=("+strict")
[ "$QUIET" = 1 ]  && PLUS+=("+quiet")

# `|| true`: $fatal exits non-zero; the FAIL / PASS lines decide below
OUTPUT="$("$BUILD/sim" "${PLUS[@]}" 2>&1)" || true
echo "$OUTPUT"
echo "$OUTPUT" | grep -qE "FAIL|%Error" && { echo "pge_batch: FAIL"; exit 1; } || true
echo "$OUTPUT" | grep -q "PASS" || { echo "pge_batch: no PASS marker"; exit 1; }
[ "$KEEP" = 1 ] && echo "build kept in $BUILD" || true
