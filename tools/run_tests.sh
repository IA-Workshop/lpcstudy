#!/usr/bin/env bash
# Run tests through pytest on the correct device, in parallel.
#
# Usage:
#   tools/run_tests.sh <tier> [--background] [pytest options] [path]...
#   tools/run_tests.sh gate
#
#   tier   unit | integration | slow | gpu. Without a path, the whole tier runs.
#   gate   the whole unit and integration tiers: the check before a merge.
#   path   a file or folder under tests/<tier>, with an optional ::test id.
#          Give an option and its value as one word (--maxfail=1, not
#          --maxfail 1), so that the value is not read as a path.
#
# CPU use. The run uses LPC_THREADS CPUs (default 4). A folder, or more than
# one file, runs in LPC_THREADS processes with one thread each (pytest-xdist).
# A single file runs in one process with LPC_THREADS threads. If `jobpool` is
# on PATH, the run holds LPC_THREADS slots of the shared pool. LPC_JOBPOOL=0
# turns that off.
#
# Device. unit, integration and slow run on the CPU only. gpu takes the GPU
# lock ${LPC_GPU_LOCK:-/tmp/lpcstudy-gpu.lock} and stops with exit code 75 if
# another job holds it for LPC_GPU_WAIT seconds (default 30).
#
# Time limit. The limit only stops a run that hangs. LPC_TEST_TIMEOUT sets
# another number of seconds.
#
# --background runs detached. The log goes to runs/tests/<tier>-<stamp>.log
# and the exit code to <log>.exit.
#
# LPC_PYTHON selects the interpreter (else <root>/.venv/bin/python, else
# python3). The script never sets XLA_FLAGS: an unknown entry stops XLA.
#
# Exit codes: 64 usage error, 75 GPU busy, 124 or 137 time limit, else the
# exit code of pytest.

set -u

caller="$PWD"
self="$(realpath "${BASH_SOURCE[0]}")"
root="$(cd "$(dirname "$self")/.." && pwd -P)"

refuse() {
    echo "run_tests.sh: refused: $1" >&2
    exit 64
}

tier="${1:-}"
[ "$#" -eq 0 ] || shift
case "$tier" in
    unit) limit=1800 ;;
    integration) limit=3600 ;;
    slow) limit=14400 ;;
    gpu) limit=7200 ;;
    gate)
        [ "$#" -eq 0 ] || refuse "gate takes no arguments"
        worst=0
        for part in unit integration; do
            "$self" "$part" || worst=$?
        done
        exit "$worst"
        ;;
    *) refuse "usage: run_tests.sh <unit|integration|slow|gpu|gate> [--background] [pytest options] [path]..." ;;
esac

limit="${LPC_TEST_TIMEOUT:-$limit}"
[[ "$limit" =~ ^[1-9][0-9]*$ ]] || refuse "LPC_TEST_TIMEOUT must be a positive integer, got '$limit'"
threads="${LPC_THREADS:-4}"
[[ "$threads" =~ ^[1-9][0-9]?$ ]] || refuse "LPC_THREADS must be an integer from 1 to 99, got '$threads'"
wait_s="${LPC_GPU_WAIT:-30}"
[[ "$wait_s" =~ ^[0-9]+$ ]] || refuse "LPC_GPU_WAIT must be a number of seconds, got '$wait_s'"

options=()
paths=()
background=0
parallel=0
for arg in "$@"; do
    case "$arg" in
        --background) background=1 ;;
        -*) options+=("$arg") ;;
        *)
            file="${arg%%::*}"
            [ -n "$file" ] || refuse "empty path"
            absolute="$(cd "$caller" && realpath -m -- "$file")"
            case "$absolute" in
                "$root/tests/$tier" | "$root/tests/$tier"/*) ;;
                *) refuse "path '$arg' is not in tests/$tier" ;;
            esac
            [ -e "$absolute" ] || refuse "path '$file' does not exist"
            [ ! -d "$absolute" ] || parallel=1
            paths+=("${absolute#"$root"/}${arg:${#file}}")
            ;;
    esac
done
[ "${#paths[@]}" -ge 1 ] || paths=("tests/$tier")
if [ "${#paths[@]}" -gt 1 ] || [ "${paths[0]}" = "tests/$tier" ]; then parallel=1; fi

cd "$root" || exit 64

if [ "$background" -eq 1 ]; then
    mkdir -p "$root/runs/tests"
    log="$root/runs/tests/$tier-$(date -u +%Y%m%dT%H%M%SZ)-$$.log"
    nohup bash -c '"$@"; echo "$?" >"$0.exit"' "$log" "$self" "$tier" "${options[@]}" "${paths[@]}" \
        >"$log" 2>&1 </dev/null &
    echo "pid=$! log=$log"
    exit 0
fi

if [ -n "${LPC_PYTHON:-}" ]; then
    py="$LPC_PYTHON"
elif [ -x "$root/.venv/bin/python" ]; then
    py="$root/.venv/bin/python"
else
    py=python3
fi

# LPC_THREADS becomes the thread count of each process. The tests that start
# a study run read it, and the run provenance records it.
workers=()
per_process="$threads"
if [ "$tier" != gpu ] && [ "$parallel" -eq 1 ] && [ "$threads" -gt 1 ]; then
    if "$py" -c "import xdist" 2>/dev/null; then
        # loadfile keeps the tests of one file in one process, so its module
        # fixtures are made one time.
        workers=(-n "$threads" --dist loadfile)
        per_process=1
    else
        echo "run_tests.sh: pytest-xdist is not installed, so the tests run one at a time (uv pip install -r requirements.txt)" >&2
    fi
fi
export LPC_THREADS="$per_process" OMP_NUM_THREADS="$per_process" MKL_NUM_THREADS="$per_process"
export OPENBLAS_NUM_THREADS="$per_process" PJRT_NPROC="$per_process" NPROC="$per_process"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ "$tier" = gpu ]; then
    export JAX_PLATFORMS=cuda,cpu
    lock="${LPC_GPU_LOCK:-/tmp/lpcstudy-gpu.lock}"
    { exec 9>>"$lock"; } 2>/dev/null || refuse "cannot open the GPU lock file '$lock'"
    flock -w "$wait_s" 9 || {
        echo "run_tests.sh: GPU busy (lock '$lock' held for ${wait_s} s)" >&2
        exit 75
    }
else
    export JAX_PLATFORMS=cpu
fi

runner=()
# Inside a pool job (JOBPOOL_HELD set), the parent already holds the slots.
if [ "${LPC_JOBPOOL:-1}" != 0 ] && [ -z "${JOBPOOL_HELD:-}" ] \
    && command -v jobpool >/dev/null 2>&1; then
    runner=(jobpool run --cpus "$threads" --)
fi
"${runner[@]}" timeout --kill-after=30 "$limit" \
    "$py" -m pytest -q --tb=short -rfE "${workers[@]}" "${options[@]}" "${paths[@]}"
code=$?
if [ "$code" -eq 124 ] || [ "$code" -eq 137 ]; then
    echo "run_tests.sh: TIMEOUT (exit $code): stopped at the $limit s limit, or killed from outside. Set LPC_TEST_TIMEOUT for a longer limit." >&2
fi
exit "$code"
