#!/usr/bin/env bash
# apply_patches.sh - apply patches/ to the pristine magic-state-cultivation
# submodule (upstream/).  Idempotent: resets upstream/ to its pinned state, then
# applies every patch in order.  Run after cloning and after a submodule update.
#   0001 - int() casts for sinter stats (numpy >= 2)
#   0002 - timed gap-decode methods on CompiledDesaturationSampler

set -euo pipefail
cd "$(dirname "$0")/upstream"

git checkout -- src
for p in ../patches/*.patch; do
    git apply "$p"
    echo "applied $(basename "$p")"
done
echo "OK: upstream patched ($(git diff --stat | tail -1))"
