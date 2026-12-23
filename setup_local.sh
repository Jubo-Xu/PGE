#!/usr/bin/env bash
# setup_local.sh - machine-local setup: large generated files on a local disk
# instead of the quota-limited $HOME.  Idempotent.
#
# Usage:
#   ./setup_local.sh                 # keep everything in the repo
#   ./setup_local.sh /data/$USER     # outputs and emulator build on a bigger disk
#
# With a data dir: symlinks out/, hardware/emulator/build and experiments/runs into
# <data>/PGE_outputs.  Always: checks out the cultivation submodule and applies
# its patches, checks out the postselectors/*/upstream submodules, writes .pge.env.

set -euo pipefail

if [ $# -gt 1 ]; then
    echo "usage: $0 [<local-data-dir>]   e.g. $0 /data/\$USER   (no argument: keep everything in the repo)" >&2
    exit 1
fi
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

CULTIV="protocols/magic_state_cultivation"
LPS="postselectors/ldpc_post_selection"

write_config() {   # <out dir> -> .pge.env
    printf '%s\n' "# written by setup_local.sh; not committed. Environment variables override." \
        "PGE_OUT=$1" > .pge.env
    echo "config written to .pge.env"
}

apply_cultiv_patches() {
    if [ ! -f "$CULTIV/upstream/src/cultiv/__init__.py" ]; then
        git submodule update --init "$CULTIV/upstream"
    fi
    "./$CULTIV/apply_patches.sh"
}

init_postselectors() {   # third-party gap estimators, imported from their upstream/src
    if [ ! -f "$LPS/upstream/src/ldpc_post_selection/__init__.py" ]; then
        git submodule update --init "$LPS/upstream"      # no --recursive: its own submodule is unused
    fi
}

# --- in-repo mode ----------------------------------------------------------
if [ $# -eq 0 ]; then
    apply_cultiv_patches
    init_postselectors
    mkdir -p out
    write_config "$REPO_ROOT/out"
    echo "outputs -> $REPO_ROOT/out"
    echo "OK: setup complete"
    exit 0
fi

# --- local-disk mode -------------------------------------------------------
DATA_DIR="$(readlink -f "$1")"
OUTS="$DATA_DIR/PGE_outputs"

mkdir -p "$OUTS/emulator_build" "$OUTS/out" "$OUTS/experiments_runs"
ln -sfn "$OUTS/out" out
ln -sfn "$OUTS/emulator_build" hardware/emulator/build
ln -sfn "$OUTS/experiments_runs" experiments/runs
echo "outputs -> $OUTS"

apply_cultiv_patches
init_postselectors
write_config "$OUTS/out"
echo "OK: local setup complete"
