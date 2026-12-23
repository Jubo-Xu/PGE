#!/usr/bin/env bash
# run_tests.sh - run the algorithm tests (reference models, pge_jit, C++ core).
#
# Usage (from anywhere):
#   bash algorithms/run_tests.sh
#
# Python: the interpreter on PATH (activate the `pge` env from environment.yml,
# or the development env `basic_quantum`), or set PYTHON=/path/to/python.
#
# Exit code: 0 if every test file passes, 1 otherwise.

set -euo pipefail

ALGORITHMS_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$ALGORITHMS_DIR/.." && pwd)"

# cultiv lives in the cultivation submodule: the reference-model tests build
# their circuits with it, so it goes on PYTHONPATH without a pip install.
CULTIV_SRC="$REPO_ROOT/protocols/magic_state_cultivation/upstream/src"
PYTHON="env PYTHONPATH=${CULTIV_SRC}:${ALGORITHMS_DIR}:${PYTHONPATH:-} ${PYTHON:-python}"

PASS=0
FAIL=0
FAILURES=()
OUT="$(mktemp)"
trap 'rm -f "$OUT"' EXIT

run_step() {
    local label="$1"; shift
    printf "  %-55s" "$label ..."
    if "$@" > "$OUT" 2>&1; then
        echo "PASS"
        (( PASS++ )) || true
    else
        echo "FAIL"
        (( FAIL++ )) || true
        FAILURES+=("$label")
        sed 's/^/    /' "$OUT"
    fi
}

cd "$ALGORITHMS_DIR"

echo ""
echo "================================================================"
echo "1. Reference models (dense numpy): test_python/"
echo "================================================================"
for f in test_python/test_*.py; do
    run_step "$f" $PYTHON -m pytest -q --tb=short "$f"
done

echo ""
echo "================================================================"
echo "2. Streaming models (pge_jit): pge_jit/test_python/"
echo "================================================================"
for f in pge_jit/test_python/test_*.py; do
    [ -e "$f" ] || continue
    run_step "$f" $PYTHON -m pytest -q --tb=short "$f"
done

echo ""
echo "================================================================"
echo "3. C++ core (pge package): pge/tests/"
echo "================================================================"
if $PYTHON -c "import pge._core" > /dev/null 2>&1; then
    for f in pge/tests/test_*.py; do
        [ -e "$f" ] || continue
        run_step "$f" $PYTHON -m pytest -q --tb=short "$f"
    done
else
    echo "  pge._core not built: pip install -e algorithms/ --no-build-isolation (skipped)"
fi

TOTAL=$(( PASS + FAIL ))
echo ""
echo "================================================================"
echo "Results: $PASS / $TOTAL passed"
if [ ${#FAILURES[@]} -gt 0 ]; then
    echo "Failed:"
    for f in "${FAILURES[@]}"; do
        echo "  - $f"
    done
    exit 1
fi
echo "All tests passed."
