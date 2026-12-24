#!/usr/bin/env bash
# Rebuild the verdicts of both confirmatory results from their stored records.
#
# Usage: tools/check_results.sh
#
# The check needs no seed, no GPU and no long run. It takes less than a minute:
#
#   1. The promoted files still have their recorded SHA-256 hashes.
#   2. The ledger, the hash-chained record of the decisions, is intact.
#   3. CONF-1: the frozen code (tag freeze-1) reads the promoted results.json,
#      combines the stored verdicts of the systems, and writes RESULTS.md again.
#      It must equal the promoted file, except for the "UNPROMOTED" label,
#      which the promotion removed.
#   4. Phase J: the frozen code (tag freeze-j) applies the pre-registered rule
#      to the promoted records of the five seeds. The verdict table must equal
#      the promoted one.
#
# It shows that the reported verdicts follow from the stored records. It does
# not show that a new run gives the same records: see REPRODUCE.md for that.
#
# The script only reads the repository. It works in a temporary folder.
# LPC_PYTHON selects the interpreter (else <root>/.venv/bin/python, else
# python3). Exit codes: 0 all checks pass, 1 a check fails, 64 a tag is missing.

set -uo pipefail

root="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd -P)"
cd "$root" || exit 64
if [ -n "${LPC_PYTHON:-}" ]; then
    py="$LPC_PYTHON"
elif [ -x "$root/.venv/bin/python" ]; then
    py="$root/.venv/bin/python"
else
    py=python3
fi
for tag in freeze-1 freeze-j; do
    git rev-parse -q --verify "refs/tags/$tag" >/dev/null || {
        echo "check_results.sh: tag $tag is missing (run: git fetch --tags)" >&2
        exit 64
    }
done

export JAX_PLATFORMS=cpu
# An editable install must not replace the frozen code with the current code.
export PYTHONPATH=.
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failed=0

report() { # report <exit code> <text>
    if [ "$1" -eq 0 ]; then
        echo "PASS  $2"
    else
        echo "FAIL  $2"
        failed=1
    fi
}

frozen_code() { # frozen_code <tag>: unpack the code of a tag
    mkdir "$work/$1" && git archive "$1" lpcstudy tools docs/study seeds | tar -x -C "$work/$1"
}

sha256sum --quiet -c promoted/CONF-1.sha256 promoted/phase-J.sha256
report $? "promoted files have their recorded hashes"

"$py" tools/ledger.py verify
report $? "ledger chain is intact"

conf1() {
    frozen_code freeze-1 && mkdir -p "$work/conf1/full" || return 1
    cp promoted/CONF-1/results.json "$work/conf1/full/" || return 1
    (cd "$work/freeze-1" && "$py" -m lpcstudy --preset full --report-only \
        --out "$work/conf1" >"$work/conf1.log" 2>&1) || { tail -n 5 "$work/conf1.log"; return 1; }
    # Remove the label and the empty line after it.
    sed '/^\*\*CONFIRMATORY: UNPROMOTED\*\*$/,+1d' "$work/conf1/full/RESULTS.md" \
        | diff - promoted/CONF-1/RESULTS.md
}
conf1
report $? "CONF-1: RESULTS.md follows from the stored results.json"

phase_j() {
    local base="$work/freeze-j/runs/confirmatory" study=../../docs/study/preregistration_phase_j
    local n run dirs=()
    frozen_code freeze-j || return 1
    # Restore the folder layout of the run, which the tool expects.
    for n in 5 6 7 8 9; do
        run="$base/phasej-CONF-$n"
        mkdir -p "$run/phasej/cache" "$run/contrib-j"
        cp "promoted/phase-J/CONF-$n/results.json" "$run/phasej/" || return 1
        cp "promoted/phase-J/CONF-$n/"{contrib,ce}.json "$run/contrib-j/" || return 1
        cp "$work/freeze-j/docs/study/preregistration_phase_j/lyapunov.json" "$run/phasej/cache/" || return 1
        dirs+=("phasej-CONF-$n/contrib-j")
    done
    (cd "$base" && PYTHONPATH=../.. "$py" ../../tools/lpc_confirm.py --claims "$study/claims.json" \
        --pinned "$study/lyapunov.json" "${dirs[@]}" --out confirm >confirm.log 2>&1) \
        || { tail -n 5 "$base/confirm.log"; return 1; }
    diff "$base/confirm/confirm.md" promoted/phase-J/confirm/confirm.md
}
phase_j
report $? "phase J: the verdict table follows from the stored records"

exit "$failed"
