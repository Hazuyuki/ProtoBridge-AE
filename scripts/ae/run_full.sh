#!/usr/bin/env bash
# Run the artifact for the results reported in the paper.
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
    cat <<'HELP'
Usage: scripts/ae/run_full.sh [OUTPUT_DIRECTORY]

The default output directory is runs/paper. Set AE_WORKERS to the number of CPU
workers (default 16) and AE_RESUME=1 to resume. Each figure has a separate CSV
in OUTPUT_DIRECTORY/figures (for example, fig12.csv).
The full evaluation uses the external checkouts described in doc/AE_REPRODUCE.md.
HELP
    exit 0
fi
if (( $# > 1 )); then
    echo 'Usage: scripts/ae/run_full.sh [OUTPUT_DIRECTORY]' >&2
    exit 2
fi
repo="$(cd -- "$(dirname -- "$0")/../.." && pwd)"
out="${1:-$repo/runs/paper}"
mkdir -p -- "$out"
out="$(realpath -- "$out")"
export PYTHONPYCACHEPREFIX="$out/pycache"
options=(--output "$out" --workers "${AE_WORKERS:-16}")
if [[ "${AE_RESUME:-0}" == 1 ]]; then options+=(--resume); fi
exec python3 "$repo/scripts/ae/reproduce.py" all "${options[@]}"
