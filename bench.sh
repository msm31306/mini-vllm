#!/usr/bin/env bash
# Tests, micro-benchmarks, the HTTP benchmark and charts. About 10 minutes on an M-series MacBook.
set -euo pipefail
cd "$(dirname "$0")"
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}" MPLCONFIGDIR="${MPLCONFIGDIR:-$PWD/.cache/mpl}"

python -m pytest -q
python -m bench.microbench
sleep 20  # let a fanless laptop cool down before the long run
python -m bench.run_bench "$@"
python -m bench.plot
