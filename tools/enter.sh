#!/usr/bin/env bash
# Make one ledger entry: tools/enter.sh <type> "<one-line text>" [options]. See tools/enter.py.
exec python3 -I "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/enter.py" "$@"
