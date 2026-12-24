#!/usr/bin/env bash
# Sealed runs of methods version 4, CONF-10 to CONF-14. Human owner only.
#
# Run from the root of a clean checkout of the tag freeze-v4:
#   bash tools/run_sealed_v4.sh
# To check a stored copy of the seeds against the ledger and start nothing (any commit):
#   bash tools/run_sealed_v4.sh --check
#
# 1. Asks for the five lines "CONF-n <seed> <salt>" (one paste, hidden input, any order) and
#    checks each pair against its ledger commitment before anything runs. The script writes
#    no seed and no salt to disk.
# 2. Detaches (setsid nohup), takes the GPU lock once and holds it for the whole session,
#    then runs tools/error_law.py --sealed for each seed, one at a time:
#      runs/confirmatory/v4/CONF-n        official
#      runs/confirmatory/v4/CONF-n-regen  second run, to check that the values repeat
# 3. Combines the official runs: runs/confirmatory/v4/combined.json.
# A refused or crashed run is logged and not repeated; the next run starts.
#
# Progress: runs/confirmatory/v4-runs.log (one line per run start and end).
# Exit 75 when the GPU lock is held; 64 on a bad input or tree.
set -uo pipefail

ids=(CONF-10 CONF-11 CONF-12 CONF-13 CONF-14)
tag=freeze-v4
py="${LPC_PYTHON:-.venv/bin/python}"
lock="${LPC_GPU_LOCK:-/tmp/lpcstudy-gpu.lock}"
root=runs/confirmatory/v4
log=runs/confirmatory/v4-runs.log

say() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
refuse() { echo "run_sealed_v4: $*" >&2; exit "${2:-64}"; }

if [ "${_LPC_V4_STAGE:-}" != run ]; then
    # ---- Foreground: checks and seed entry ----
    check=0
    case "${1:-}" in
        "") ;;
        --check) check=1 ;;
        *) refuse "usage: run_sealed_v4.sh [--check]" ;;
    esac
    [ -f tools/error_law.py ] || refuse "run from the root of the repository"
    "$py" -c 'import lpcstudy' 2>/dev/null || refuse "cannot import lpcstudy with $py (set LPC_PYTHON)"
    if [ "$check" -eq 0 ]; then
        git tag --points-at HEAD | grep -qx "$tag" || refuse "HEAD is not tag $tag"
        [ -z "$(git status --porcelain)" ] || refuse "the working tree is not clean"
        [ ! -e "$root" ] || refuse "$root exists; never overwritten"
        flock -n "$lock" true || refuse "the GPU lock is held" 75
    fi

    echo "Paste the five lines 'CONF-n <seed> <salt>' (input hidden; press Enter after the last line):"
    declare -A seen=()
    while [ "${#seen[@]}" -lt "${#ids[@]}" ]; do
        IFS= read -rs line || [ -n "$line" ] \
            || refuse "input ended after ${#seen[@]} of ${#ids[@]} lines; nothing was started"
        read -r id seed salt extra <<<"$line"
        [ -n "${id:-}" ] || continue
        [[ " ${ids[*]} " == *" $id "* ]] || refuse "a line does not start with one of ${ids[*]}; nothing was started"
        [ -z "${seen[$id]:-}" ] || refuse "$id was given twice; nothing was started"
        [ -n "${salt:-}" ] && [ -z "${extra:-}" ] || refuse "$id: expected '$id <seed> <salt>'; nothing was started"
        if ! LPC_CONF_SEED="$seed" LPC_CONF_SALT="$salt" "$py" -c '
import os, sys
from lpcstudy.seeds import LEDGER_PATH, SeedRefusal, confirmatory_seed
try:
    confirmatory_seed(os.environ, LEDGER_PATH, sys.argv[1])
except SeedRefusal as exc:
    sys.exit(f"{sys.argv[1]}: {exc}")
' "$id"; then
            refuse "$id: seed or salt rejected; nothing was started"
        fi
        var="${id/-/}"
        export "${var}_SEED=$seed" "${var}_SALT=$salt"
        seen[$id]=1
        echo "$id: matches its ledger commitment"
    done
    unset line seed salt
    if [ "$check" -eq 1 ]; then
        echo "All ${#ids[@]} seeds match their ledger commitments. Nothing was started."
        exit 0
    fi

    mkdir -p "$root"
    export _LPC_V4_STAGE=run
    setsid nohup bash "$0" >>"$log" 2>&1 </dev/null &
    echo "Started in the background (pid $!): ten runs, one at a time."
    echo "Progress: tail -n 20 $log"
    exit 0
fi

# ---- Background: the runs ----
exec 9>>"$lock"
flock -n 9 || { say "GPU lock held; nothing run"; exit 75; }
# This script holds the lock for its children.
export LPC_SCREEN_CHILD=1
unset JAX_COMPILATION_CACHE_DIR
say "session start: commit $(git rev-parse HEAD), python $py, GPU lock held"

failed=0
for suffix in "" -regen; do
    for id in "${ids[@]}"; do
        var="${id/-/}"
        seed_var="${var}_SEED" salt_var="${var}_SALT"
        out="$root/$id$suffix"
        say "start $id${suffix:- official} -> $out"
        start=$(date +%s)
        LPC_CONF_SEED="${!seed_var}" LPC_CONF_SALT="${!salt_var}" \
            "$py" tools/error_law.py --device gpu --sealed "$id" --out "$out" \
            >"$root/$id$suffix.log" 2>&1
        rc=$?
        [ "$rc" -eq 0 ] || failed=$((failed + 1))
        say "end   $id${suffix:- official} exit=$rc seconds=$(( $(date +%s) - start ))"
    done
done
for id in "${ids[@]}"; do unset "${id/-/}_SEED" "${id/-/}_SALT"; done
"$py" tools/error_law.py --combine "$root" || failed=$((failed + 1))
say "session end: 10 runs, $failed steps with a nonzero exit"
