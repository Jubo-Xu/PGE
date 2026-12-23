#!/usr/bin/env bash
# run_synth.sh - run the Vivado stages of gen_synth.py bundles, locally or on a remote host.
#
# Usage: run_synth.sh <bundle root> [<bundle name> ...]     default: every bundle under the root
#
# Settings from hardware/synth/vivado.env (start from vivado.env.example) or the environment:
#   VIVADO_MODE        local or remote
#   VIVADO_SETTINGS    Vivado's settings64.sh (on the remote host in remote mode)
#   VIVADO_LICENSE     licence server, optional
#   VIVADO_JOBS        bundles run in parallel, default 2
#   VIVADO_STAGES      stages to run, default "synth sim_behav sim_post"
#   VIVADO_HOST        remote mode: ssh host
#   VIVADO_REMOTE_DIR  remote mode: work directory on the host
#
# Stages per bundle: synth (tcl/synth.tcl), sim_behav.sh, sim_post.sh, each writing
# runs/<stage>/summary.json; a stage whose summary exists is skipped, a failed stage stops
# the bundle.  Remote mode copies the bundle over (runs/ excluded) and the results back.
# Then: python hardware/synth/collect_synth.py <bundle root>
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
[ -f "$HERE/vivado.env" ] && { set -a; . "$HERE/vivado.env"; set +a; }
ROOT="$(readlink -f "${1:?usage: run_synth.sh <bundle root> [name...]}")"; shift
MODE="${VIVADO_MODE:?set VIVADO_MODE=local|remote in hardware/synth/vivado.env}"
SETTINGS="${VIVADO_SETTINGS:?set VIVADO_SETTINGS=/path/to/Vivado/<ver>/settings64.sh}"
JOBS="${VIVADO_JOBS:-2}"
LICENSE="${VIVADO_LICENSE:-}"
STAGES="${VIVADO_STAGES:-synth sim_behav sim_post}"
NAMES=("$@")
if [ ${#NAMES[@]} -eq 0 ]; then      # every bundle under the root
    NAMES=(); for d in "$ROOT"/*/; do [ -f "$d/bundle.json" ] && NAMES+=("$(basename "$d")"); done
fi

# Runs on the Vivado machine: <root> <jobs> <settings> <licence> <stages> <bundle names...>.
LOOP='
ROOT=$1; JOBS=$2; SETTINGS=$3; LICENSE=$4; STAGES=$5; shift 5
export LC_ALL=C; unset LANGUAGE
[ -n "$LICENSE" ] && export XILINXD_LICENSE_FILE="$LICENSE"
source "$SETTINGS" > /dev/null
run_bundle() {   # <bundle dir> <stages>
    local B=$1 STAGES=$2 n t0 rc st
    n=$(basename "$B")
    for st in $STAGES; do
        if [ -f "$B/runs/$st/summary.json" ]; then echo "$n/$st: skip (done)"; continue; fi
        mkdir -p "$B/runs/$st"; t0=$SECONDS
        case "$st" in
          synth)
            ( cd "$B/runs/synth" && vivado -mode batch -source "$B/tcl/synth.tcl" -log vivado.log -journal vivado.jou > stdout.txt 2>&1 ); rc=$?
            echo "$n/synth: rc=$rc $((SECONDS - t0))s $(grep -o "SYNTH_DONE.*" "$B/runs/synth/vivado.log" 2>/dev/null || grep -m1 "^ERROR" "$B/runs/synth/vivado.log" 2>/dev/null || true)" ;;
          sim_behav|sim_post)
            bash "$B/$st.sh" > "$B/runs/$st/stdout.txt" 2>&1; rc=$?
            echo "$n/$st: rc=$rc $((SECONDS - t0))s $(grep -E "^shots|netlist vs RTL|FAIL" "$B/runs/$st/stdout.txt" | tr "\n" " ")" ;;
          *) echo "$n: unknown stage $st"; rc=2 ;;
        esac
        [ "$rc" = 0 ] || { echo "$n: stage $st failed, bundle stopped"; return 0; }
    done
}
export -f run_bundle
printf "%s\n" "$@" | sed "s|^|$ROOT/|" | xargs -P "$JOBS" -I{} bash -c "run_bundle \"{}\" \"$STAGES\""
'

case "$MODE" in
  local)
    bash -c "$LOOP" _ "$ROOT" "$JOBS" "$SETTINGS" "$LICENSE" "$STAGES" "${NAMES[@]}"
    ;;
  remote)
    HOST="${VIVADO_HOST:?set VIVADO_HOST for remote mode}"
    REMOTE="${VIVADO_REMOTE_DIR:?set VIVADO_REMOTE_DIR for remote mode}"
    ssh "$HOST" "mkdir -p '$REMOTE'"
    for n in "${NAMES[@]}"; do
        rsync -a --exclude 'runs/' "$ROOT/$n/" "$HOST:$REMOTE/$n/"
        # only the summaries decide skips
        [ -d "$ROOT/$n/runs" ] && rsync -a --include='*/' --include='summary.json' --exclude='*' "$ROOT/$n/runs/" "$HOST:$REMOTE/$n/runs/" || true
    done
    # ssh joins its arguments with spaces and the remote shell splits them again: quote each
    ARGS=$(printf ' %q' "$REMOTE" "$JOBS" "$SETTINGS" "$LICENSE" "$STAGES" "${NAMES[@]}")
    ssh "$HOST" "bash -s --$ARGS" <<< "$LOOP"
    for n in "${NAMES[@]}"; do
        mkdir -p "$ROOT/$n/runs"
        KEEP=(--exclude='xsim.dir/' --include='*/' --include='blocks.csv' --include='summary.json' --include='compare.json' --include='*.rpt'
              --include='vivado.log' --include='stdout.txt' --include='xsim.log' --include='x*.log'
              --include='shots.csv' --include='post_synth.v' --exclude='*')
        rsync -a "${KEEP[@]}" "$HOST:$REMOTE/$n/runs/" "$ROOT/$n/runs/"
    done
    ;;
  *) echo "VIVADO_MODE must be local or remote (got '$MODE')" >&2; exit 1 ;;
esac
