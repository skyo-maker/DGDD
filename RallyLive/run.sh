#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LD_LIBRARY_PATH="/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
if [[ ${1:-} == --ensure ]]; then
    if [[ -f server.pid ]] && kill -0 "$(cat server.pid)" 2>/dev/null && grep -qa 'server.py' "/proc/$(cat server.pid)/cmdline"; then
        echo "RallyLive already running"
        exit 0
    fi
    nohup venv/bin/python -u server.py </dev/null >server.log 2>&1 &
    echo $! > server.pid
    for i in {1..30}; do
        if grep -q '^READY' server.log; then tail -1 server.log; exit 0; fi
        kill -0 "$!" 2>/dev/null || break
        sleep 1
    done
    tail -12 server.log
    exit 1
fi
exec venv/bin/python -u server.py "$@"
