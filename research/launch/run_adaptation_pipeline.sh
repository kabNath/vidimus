#!/usr/bin/env bash
# B3-B5 adaptation of the pretrained 98.3M model, from one command.
#
#   bash research/launch/run_adaptation_pipeline.sh
#
# Phases, each gated on the one before:
#   prepare  licence-checked corpora, five verifiable task families, splits on
#            the SOURCE SENTENCE (so no sentence appears in two splits), a
#            sealed test digest, and contamination against the pretraining text
#   b3       continued pretraining on the technical subset with general replay;
#            gate: general-domain loss must not degrade past the budget
#   b4       SFT, three methods (full, LoRA, QLoRA) x two arms (with and
#            without B3), so B3's contribution is isolated;
#            gate: the fine-tuned model must beat the majority-class baseline
#   b5       DPO and RLVR, ONLY past B4's gate
#   attest   a signed record under a persistent key whose fingerprint is
#            registered separately
#
# Nothing in the pretraining run is modified: its checkpoint is opened
# read-only and every output goes to $AIB_WORK/adapt/<stamp>/.
#
# Tomorrow:
#   bash research/launch/run_adaptation_pipeline.sh --status
#   touch $AIB_WORK/STOP      stop cleanly between phases
#   bash research/launch/run_adaptation_pipeline.sh --resume
#   bash research/launch/run_adaptation_pipeline.sh --resume-from b4
#       continues in the newest run directory at B4, without re-running B3
#       and without touching any existing receipt or checkpoint
#
# Environment:
#   AIB_BASE_RUN   pretraining run dir (default: the newest)
#   AIB_MAX_HOURS  wall-clock budget across all phases (default 6)
#   AIB_KEY_DIR    where the private signing key lives (default ~/.vidimus-keys,
#                  mode 0700; the key itself 0600, never committed, never printed)

set -euo pipefail

WORK="${AIB_WORK:-/mnt/d/ai-assurance-bench}"
VENV="$WORK/.venv-project1"
REPO="${AIB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
MAX_HOURS="${AIB_MAX_HOURS:-6}"
LOGS="$WORK/logs"; mkdir -p "$LOGS"

BASE_RUN="${AIB_BASE_RUN:-}"
if [ -z "$BASE_RUN" ]; then
    if [ -L "$WORK/runs/latest" ]; then BASE_RUN="$(readlink -f "$WORK/runs/latest")"
    else BASE_RUN="$(ls -1d "$WORK"/runs/2*/ 2>/dev/null | sort | tail -1)"; fi
fi
BASE_RUN="${BASE_RUN%/}"
[ -f "$BASE_RUN/checkpoint.pt" ] || { echo "FATAL: no checkpoint in '$BASE_RUN'. Set AIB_BASE_RUN." >&2; exit 1; }
[ -x "$VENV/bin/python" ] || { echo "FATAL: no environment at $VENV." >&2; exit 1; }
case "$VENV" in *[Bb]oussole*) echo "FATAL: Boussole path." >&2; exit 1 ;; esac

OUT="${AIB_ADAPT_OUT:-$WORK/adapt/$(date -u +%Y%m%dT%H%M%SZ)}"
FROM=""
# --resume-from <stage> continues in the newest run directory from that
# stage, keeping every earlier receipt and artefact exactly as it is.
if [ "${1:-}" = "--resume-from" ]; then
    FROM="${2:?usage: --resume-from prepare|b3|b4|b5|attest}"
    OUT="$(ls -1d "$WORK"/adapt/2*/ 2>/dev/null | sort | tail -1)"; OUT="${OUT%/}"
    [ -n "$OUT" ] || { echo "FATAL: no run to resume." >&2; exit 1; }
    rm -f "$WORK/STOP"
    shift 2 || true
    set -- "--resumed" "$@"
fi
if [ "${1:-}" = "--resume" ]; then
    OUT="$(ls -1d "$WORK"/adapt/2*/ 2>/dev/null | sort | tail -1)"; OUT="${OUT%/}"
    [ -n "$OUT" ] || { echo "FATAL: nothing to resume." >&2; exit 1; }
    rm -f "$WORK/STOP"
fi

if [ "${1:-}" = "--status" ]; then
    LAST="$(ls -1d "$WORK"/adapt/2*/ 2>/dev/null | sort | tail -1)"
    echo "base run: $BASE_RUN"
    echo "adapt run: ${LAST:-none}"
    [ -n "$LAST" ] && for p in prepare b3 b4 b5 attest; do
        f="${LAST%/}/$p.json"
        if [ -f "$f" ]; then
            st=$("$VENV/bin/python" -c "import json,sys;print(json.load(open('$f')).get('status','done'))" 2>/dev/null || echo done)
            echo "  $p: $st"
        else echo "  $p: not done"; fi
    done
    exit 0
fi

LOG="$LOGS/adapt-$(date -u +%Y%m%dT%H%M%SZ).log"
if [ "${AIB_DETACHED:-}" != "1" ]; then
    rm -f "$WORK/STOP"
    echo "Base run: $BASE_RUN"
    echo "Output:   $OUT"
    echo "Log:      $LOG"
    echo "Status:   bash $0 --status      Stop: touch $WORK/STOP"
    AIB_DETACHED=1 AIB_ADAPT_OUT="$OUT" AIB_BASE_RUN="$BASE_RUN" \
        AIB_FROM="$FROM" \
        setsid nohup bash "$0" "$@" >>"$LOG" 2>&1 < /dev/null &
    disown || true
    sleep 2
    echo; echo "Started (pid $!). Safe to close this window."
    exit 0
fi

# Hold the GPU lock for the whole run, so run_advanced_pipeline.sh refuses
# to start concurrently. A lock only one side takes protects nothing.
exec 9>"$WORK/.gpu.lock"
if ! flock -n 9; then
    echo "FATAL: GPU lock held by pid $(cat "$WORK/.gpu.lock" 2>/dev/null)." >&2
    exit 1
fi
echo $$ >&9

echo "=== adaptation pipeline, started $(date -u +%FT%TZ) ==="
echo "base=$BASE_RUN  out=$OUT  budget=${MAX_HOURS}h"
cd "$REPO"
export PYTHONPATH="$REPO" AIB_WORK="$WORK" PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
mkdir -p "$OUT"

EXTRA=()
[ -n "${AIB_FROM:-}" ] && EXTRA+=(--from "$AIB_FROM")
"$VENV/bin/python" -m research.adapt.pipeline all \
    --base-run "$BASE_RUN" --out "$OUT" --data-dir "$WORK/data" \
    --max-hours "$MAX_HOURS" "${EXTRA[@]}" "${@:2}"

echo
echo "=== finished $(date -u +%FT%TZ) ==="
ls -1 "$OUT" | sed 's/^/  /'
echo
echo "A blocked phase is a result: its receipt records what was measured and"
echo "why its dependants did not run. Nothing was published."
