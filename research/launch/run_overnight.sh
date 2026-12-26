#!/usr/bin/env bash
# Overnight pretraining on the university RTX 4090, from one command.
#
#   bash run_overnight.sh
#
# It detaches itself, so closing the remote desktop does not kill it: the work
# survives as long as the server and WSL keep running. WSL itself is the one
# thing this cannot protect against -- if Windows shuts down or WSL is
# terminated, the run dies, and resumes from its last checkpoint tomorrow.
#
# Stages, in order, each gated on the one before:
#   preflight  GPU present, VRAM free, disk space
#   corpus     download and prepare WikiText-103 (CC BY-SA), verify size
#   tokenizer  train the 16k byte-level BPE, check losslessness, tokenise
#   pilot      short run on REAL text: loss near ln(V), loss falls, checkpoint
#              restores with its data position, deterministic replay exact
#   train      the overnight run, only if every gate above passed
#
# Tomorrow:
#   bash run_overnight.sh --status     where it got to
#   touch /mnt/d/ai-assurance-bench/STOP    stop cleanly at the next checkpoint
#   bash run_overnight.sh --resume     continue from the last checkpoint
#
# Boussole is never read, written or resolved against: this creates its own
# environment under the work directory and refuses a Boussole-named path.

set -euo pipefail

WORK="${AIB_WORK:-/mnt/d/ai-assurance-bench}"
VENV="$WORK/.venv-project1"
LOGS="$WORK/logs"
REPO="${AIB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MAX_HOURS="${AIB_MAX_HOURS:-8}"
MAX_EPOCHS="${AIB_MAX_EPOCHS:-4}"

mkdir -p "$WORK" "$LOGS"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$LOGS/overnight-$STAMP.log"

py() { "$VENV/bin/python" -m research.launch.pipeline "$@"; }

# --- subcommands that must not detach ---------------------------------------
case "${1:-}" in
  --status)
    [ -x "$VENV/bin/python" ] || { echo "no environment at $VENV yet"; exit 1; }
    cd "$REPO" && PYTHONPATH="$REPO" py status
    echo
    echo "logs: $LOGS"
    ls -1t "$LOGS" 2>/dev/null | head -5 | sed 's/^/  /'
    exit 0 ;;
  --stop)
    touch "$WORK/STOP"
    echo "STOP file created at $WORK/STOP."
    echo "The run stops cleanly at its next checkpoint (within ~200 steps)."
    echo "Delete the file before resuming: rm $WORK/STOP"
    exit 0 ;;
esac

# --- detach once, so a dropped desktop does not kill the run ----------------
if [ "${AIB_DETACHED:-}" != "1" ]; then
    rm -f "$WORK/STOP"
    echo "Launching detached. Log: $LOG"
    echo "Follow it with:  tail -f $LOG"
    echo "Check progress:  bash $0 --status"
    echo "Stop cleanly:    bash $0 --stop"
    AIB_DETACHED=1 setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 < /dev/null &
    disown || true
    sleep 2
    echo
    echo "Started (pid $!). It is safe to close this window."
    exit 0
fi

# ===========================================================================
# detached from here on; everything goes to $LOG
# ===========================================================================
echo "=== overnight pretraining, started $(date -u +%FT%TZ) ==="
echo "work=$WORK  repo=$REPO  max_hours=$MAX_HOURS  max_epochs=$MAX_EPOCHS"

case "$VENV" in
  *[Bb]oussole*) echo "FATAL: the environment path mentions Boussole."; exit 1 ;;
esac

# --- environment ------------------------------------------------------------
if [ ! -x "$VENV/bin/python" ]; then
    echo "--- creating the Project 1 environment (Boussole untouched) ---"
    python3 -m venv "$VENV"
    "$VENV/bin/python" -m pip install --quiet --upgrade pip
    "$VENV/bin/python" -m pip install --quiet \
        torch==2.6.0 --extra-index-url https://download.pytorch.org/whl/cu124
    "$VENV/bin/python" -m pip install --quiet \
        numpy==2.2.1 pyarrow tokenizers==0.21.4 cryptography pytest
    "$VENV/bin/python" -m pip install --quiet -e "$REPO"
    "$VENV/bin/python" -m pip freeze --all > "$WORK/pip-freeze-$STAMP.txt"
else
    echo "--- environment present at $VENV ---"
fi

"$VENV/bin/python" - <<'PYCHK'
import sys, site
problems = []
if sys.prefix == sys.base_prefix:
    problems.append("not a virtual environment")
if site.ENABLE_USER_SITE:
    problems.append("user site-packages enabled: the pins are not binding")
print(f"python {sys.version.split()[0]} at {sys.prefix}")
if problems:
    print("ISOLATION FAILED: " + "; ".join(problems), file=sys.stderr)
    raise SystemExit(1)
print("isolation OK")
PYCHK

cd "$REPO"
export PYTHONPATH="$REPO"
# Read when the CUDA context is created, so it must be set before python starts.
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export AIB_WORK="$WORK"
export PYTHONUNBUFFERED=1

run_stage() {
    local name="$1"; shift
    echo
    echo "=== $name ($(date -u +%FT%TZ)) ==="
    if ! py "$@"; then
        echo
        echo "!!! stage '$name' failed. Nothing further will run."
        echo "!!! Fix the cause and re-run; completed stages are cached."
        exit 1
    fi
}

if [ "${1:-}" = "--resume" ]; then
    echo "--- resume requested: skipping to train ---"
    rm -f "$WORK/STOP"
    run_stage train train --max-hours "$MAX_HOURS" --max-epochs "$MAX_EPOCHS"
else
    run_stage preflight preflight
    run_stage corpus    corpus
    run_stage tokenizer tokenizer
    run_stage pilot     pilot
    echo
    echo "=== all gates passed; starting the overnight run ==="
    run_stage train train --max-hours "$MAX_HOURS" --max-epochs "$MAX_EPOCHS"
fi

echo
echo "=== finished $(date -u +%FT%TZ) ==="
py status
