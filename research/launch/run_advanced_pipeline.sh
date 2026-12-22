#!/usr/bin/env bash
# B6-B8 advanced pipeline. Refuses to start while B3-B4 holds the GPU.
#
#   bash research/launch/run_advanced_pipeline.sh
#
# Stages:
#   b6   neuro-symbolic verification + the three-variant benchmark  [CPU, ready]
#   b7   mechanistic interpretability                              [NOT IMPLEMENTED]
#   b8   inference performance lab                                 [NOT IMPLEMENTED]
#
# b7 and b8 are declared, not stubbed. The launcher reports them as missing
# and exits rather than running an empty stage that would produce a receipt
# implying work was done.
#
# The GPU lock is a real lock, not a convention: an advisory flock on
# $AIB_WORK/.gpu.lock, taken for the whole run. If the adaptation pipeline
# holds it, this exits immediately and says which pid holds it.

set -euo pipefail

WORK="${AIB_WORK:-/mnt/d/ai-assurance-bench}"
VENV="$WORK/.venv-project1"
REPO="${AIB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
LOCK="$WORK/.gpu.lock"
LOGS="$WORK/logs"; mkdir -p "$LOGS" "$WORK"
MAX_HOURS="${AIB_MAX_HOURS:-4}"
STAGES="${AIB_STAGES:-b6}"

MODEL="${AIB_MODEL:-}"
if [ -z "$MODEL" ] && [ -L "$WORK/runs/latest" ]; then
    MODEL="$(readlink -f "$WORK/runs/latest")/checkpoint.pt"
fi

OUT="${AIB_ADV_OUT:-$WORK/advanced/$(date -u +%Y%m%dT%H%M%SZ)}"

case "${1:-}" in
  --status)
    LAST="$(ls -1d "$WORK"/advanced/2*/ 2>/dev/null | sort | tail -1)"
    echo "model: ${MODEL:-none selected}"
    echo "lock : $([ -f "$LOCK" ] && echo "held by pid $(cat "$LOCK" 2>/dev/null)" || echo free)"
    echo "run  : ${LAST:-none}"
    [ -n "$LAST" ] && for s in b6 b7 b8; do
        [ -f "${LAST%/}/$s.json" ] && echo "  $s: done" || echo "  $s: not done"
    done
    exit 0 ;;
  --stop)
    touch "$WORK/STOP"; echo "STOP created; the run stops between stages."; exit 0 ;;
esac

# --- GPU lock ---------------------------------------------------------------
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "FATAL: the GPU lock at $LOCK is held (pid $(cat "$LOCK" 2>/dev/null))." >&2
    echo "       The adaptation pipeline (B3-B4) is probably still running." >&2
    echo "       Wait for it, or check: bash research/launch/run_adaptation_pipeline.sh --status" >&2
    exit 1
fi
echo $$ >&9

[ -x "$VENV/bin/python" ] || { echo "FATAL: no environment at $VENV." >&2; exit 1; }
case "$VENV" in *[Bb]oussole*) echo "FATAL: Boussole path." >&2; exit 1 ;; esac

LOG="$LOGS/advanced-$(date -u +%Y%m%dT%H%M%SZ).log"
if [ "${AIB_DETACHED:-}" != "1" ]; then
    rm -f "$WORK/STOP"
    echo "Model:  ${MODEL:-none}"; echo "Output: $OUT"; echo "Log:    $LOG"
    flock -u 9
    AIB_DETACHED=1 AIB_ADV_OUT="$OUT" AIB_MODEL="$MODEL" \
        setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 < /dev/null &
    disown || true; sleep 2
    echo; echo "Started (pid $!). Safe to close this window."
    exit 0
fi

echo "=== advanced pipeline, started $(date -u +%FT%TZ) ==="
echo "stages=$STAGES  model=${MODEL:-none}  budget=${MAX_HOURS}h  out=$OUT"
mkdir -p "$OUT"
cd "$REPO"; export PYTHONPATH="$REPO" AIB_WORK="$WORK" PYTHONUNBUFFERED=1
START=$(date +%s)

check_budget() {
    [ -f "$WORK/STOP" ] && { echo "STOP present; stopping."; return 1; }
    local now; now=$(date +%s)
    if [ $(( now - START )) -gt $(printf '%.0f' "$(echo "$MAX_HOURS * 3600" | bc -l)") ]; then
        echo "budget exhausted; stopping."; return 1
    fi
    return 0
}

for stage in $STAGES; do
    check_budget || break
    echo; echo "=== $stage ($(date -u +%FT%TZ)) ==="
    case "$stage" in
      b6)
        "$VENV/bin/python" - <<PY
import json, sys
sys.path.insert(0, "$REPO")
from research.neurosym.benchmark import run_comparison
r = run_comparison(out="$OUT/b6.json")
v = r["variants"]
for name, s in v.items():
    print(f"  {name:22s} acc {s['accuracy']:.3f}  false_conformant "
          f"{s['false_conformant']}  refusal {s['correct_refusal_rate']:.3f}"
          f"{'   [STUB]' if s['is_stub'] else ''}")
PY
        ;;
      b7|b8)
        echo "  $stage is NOT IMPLEMENTED. No receipt written: an empty stage"
        echo "  that wrote one would imply work that did not happen."
        ;;
      *) echo "  unknown stage $stage"; exit 1 ;;
    esac
done

echo; echo "=== finished $(date -u +%FT%TZ) ==="
ls -1 "$OUT" 2>/dev/null | sed 's/^/  /' || echo "  (no receipts)"
echo; echo "Nothing was published."
