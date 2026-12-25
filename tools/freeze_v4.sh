#!/usr/bin/env bash
# Freeze of methods version 4. Human owner only.
#
# ON HOLD since 2026-12-25: the study design changes, so this script stops at once and
# draws no seed. Only its tests set LPC_V4_ON_HOLD=no. A new script comes with the new design.
#
# Run from the root of a clean checkout, and do not pull between the two steps:
#   bash tools/freeze_v4.sh check    GPU run compared with the rehearsal, then the GPU tests
#   bash tools/freeze_v4.sh freeze   ledger entries, five sealed seeds, tag freeze-v4
#
# check
#   Repeats the rehearsal of the nine development systems on DEV-0 and compares each value
#   with runs/dev/v4-rehearsal/run1. If all values agree and the GPU tests pass, it notes the
#   commit in runs/dev/v4-checked.txt. No sealed seed is used.
# freeze
#   Needs a check of the same commit. After you type "freeze", it records the freeze in the
#   ledger, draws CONF-10 to CONF-14 with tools/seal_confirmatory_seed.py, records their
#   commitments, commits the ledger and makes the tag. It prints the seeds and salts one
#   time and writes them nowhere. Nothing is pushed.
#
# Exit 64 on a bad input or tree, 1 if a check or a step fails.
set -uo pipefail

ids=(CONF-10 CONF-11 CONF-12 CONF-13 CONF-14)
systems=(lorenz63 rossler chua rossler_hyper lorenz63_r166 rossler_z hindmarsh_rose hyper_jha lorenz96_4)
tag=freeze-v4
py="${LPC_PYTHON:-.venv/bin/python}"
reference=runs/dev/v4-rehearsal/run1
checked=runs/dev/v4-checked.txt
ledger=docs/agent/governance/ledger.jsonl
text=docs/study/methods_v4.md

refuse() { echo "freeze_v4: $*" >&2; exit "${2:-64}"; }

[ "${LPC_V4_ON_HOLD:-yes}" = no ] || refuse "version 4 is on hold since 2026-12-25; see step 4 in ROADMAP.md"

[ -f "$text" ] || refuse "run from the root of the repository"
[ -z "$(git status --porcelain)" ] || refuse "the working tree is not clean"
"$py" -c 'import lpc, lpcstudy' 2>/dev/null \
    || refuse "cannot import lpc with $py: run 'uv pip install -e .' or set LPC_PYTHON"
commit="$(git rev-parse HEAD)"

check() {
    [ -d "$reference" ] || refuse "$reference is missing"
    local out="runs/dev/v4-check-${commit:0:8}"
    [ ! -e "$out" ] || refuse "$out exists; remove it to repeat the check"
    "$py" tools/error_law.py --device gpu --seeds DEV-0 --out "$out" --systems "${systems[@]}" \
        || refuse "the GPU run failed" 1
    "$py" -c '
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from screen import count_differences
total, differing, largest = count_differences(Path(sys.argv[1]), Path(sys.argv[2]))
print(f"{differing} of {total} values differ (largest relative difference {largest:.1e})")
sys.exit(differing > 0)
' "$reference" "$out" || refuse "the values differ from the rehearsal; do not freeze" 1
    LPC_PYTHON="$py" tools/run_tests.sh gpu || refuse "the GPU tests failed" 1
    echo "$commit" >"$checked"
    echo "CHECK PASSED for commit $commit"
}

append() { "$py" tools/ledger.py append --actor "$actor" --role "human owner" "$@" || refuse "the ledger entry failed" 1; }

freeze() {
    [ "$(cat "$checked" 2>/dev/null)" = "$commit" ] || refuse "run 'check' on this commit first"
    ! git rev-parse -q --verify "refs/tags/$tag" >/dev/null || refuse "the tag $tag exists"
    "$py" tools/ledger.py verify || refuse "the ledger does not verify" 1
    local id
    for id in "${ids[@]}"; do
        ! grep -q "\"seed_id\": \"$id\"" "$ledger" || refuse "the ledger already names $id"
    done
    actor="$(git config user.name)"
    [ -n "$actor" ] || refuse "git has no user.name"

    echo "You are about to freeze $text and the code of commit $commit."
    echo "This draws the five sealed seeds. Have a place outside the repository ready for them."
    read -r -p "Type freeze to approve: " answer
    [ "$answer" = freeze ] || refuse "not approved; nothing was changed"

    append --type classification --authority "owner approval by tools/freeze_v4.sh" \
        --summary "Methods version 4 is frozen: text, code and the plan of the sealed runs of CONF-10 to CONF-14" \
        --data "{\"commit\": \"$commit\", \"tag\": \"$tag\"}" \
        --files "$text" tools/error_law.py tools/run_sealed_v4.sh requirements.txt >/dev/null
    local lines=() drawn seed salt digest
    for id in "${ids[@]}"; do
        drawn="$("$py" tools/seal_confirmatory_seed.py)" || refuse "the draw of $id failed" 1
        seed="$(sed -n 's/^CONF-1 seed *: *//p' <<<"$drawn")"
        salt="$(sed -n 's/^CONF-1 salt *: *//p' <<<"$drawn")"
        digest="$(sed -n 's/^commitment *: *//p' <<<"$drawn")"
        [ -n "$seed" ] && [ -n "$salt" ] && [ "${#digest}" -eq 64 ] || refuse "the draw of $id is not readable" 1
        append --type commitment --summary "$id commitment" \
            --data "{\"seed_id\": \"$id\", \"sha256\": \"$digest\"}" >/dev/null
        lines+=("$id $seed $salt")
    done
    echo
    echo "Save these five lines outside the repository now. They are shown one time:"
    echo
    printf '%s\n' "${lines[@]}"
    echo
    "$py" tools/ledger.py verify || refuse "the ledger does not verify" 1
    git add "$ledger" && git commit -qm "Ledger: freeze of methods version 4, CONF-10 to CONF-14 commitments" \
        || refuse "the commit failed" 1
    git tag -a "$tag" -m "Methods version 4 frozen; code of commit $commit" || refuse "the tag failed" 1
    echo "FROZEN: tag $tag. To check your saved copy: bash tools/run_sealed_v4.sh --check"
}

case "${1:-}" in
    check) check ;;
    freeze) freeze ;;
    *) refuse "usage: freeze_v4.sh check|freeze" ;;
esac
