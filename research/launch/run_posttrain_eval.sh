#!/usr/bin/env bash
# Post-training evaluation of a finished pretraining run, from one command.
#
#   bash research/launch/run_posttrain_eval.sh
#
# Stages, each gated on the one before:
#   verify    checkpoint sha256, artefact digests, Ed25519 signature, and --
#             reported separately -- whether the signing key is anchored
#             anywhere outside the record
#   evaluate  the OFFICIAL WikiText-103 test split, tokenised with the
#             tokenizer trained on train only, plus 13-gram contamination
#   generate  greedy, temperature, top-k and top-p decodes, kept whatever
#             their quality
#   plots     six training-diagnostic panels
#   export    Hugging Face GPT-2 + SafeTensors, with a logit comparison that
#             fails the stage if the export is not numerically equivalent
#   document  model card and experiment report
#   attest    a signed post-training record bound to the pretraining one
#
# It writes only into <run-dir>/posttrain/. The checkpoint, metrics log,
# tokenizer and corpus are opened read-only; nothing in the original run is
# modified. Boussole is untouched. Nothing is published anywhere.
#
# Options, all optional:
#   AIB_RUN_DIR=/path/to/runs/<stamp>     default: the newest run
#   AIB_TRUSTED_KEYS=/path/trusted-keys.json
#   AIB_CHECKPOINT_SHA256=<hex>           fails the stage on a mismatch
#   AIB_SIGNING_KEY_FILE=/path/key.pem    REQUIRED: a key already listed in
#                                         $AIB_WORK/trusted-keys.json. None is
#                                         ever created

set -euo pipefail

WORK="${AIB_WORK:-/mnt/d/ai-assurance-bench}"
VENV="$WORK/.venv-project1"
REPO="${AIB_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
RUNS="$WORK/runs"
LOGS="$WORK/logs"
mkdir -p "$LOGS"

RUN_DIR="${AIB_RUN_DIR:-}"
if [ -z "$RUN_DIR" ]; then
    if [ -L "$RUNS/latest" ]; then
        RUN_DIR="$(readlink -f "$RUNS/latest")"
    else
        RUN_DIR="$(ls -1d "$RUNS"/2*/ 2>/dev/null | sort | tail -1)"
    fi
fi
RUN_DIR="${RUN_DIR%/}"
[ -n "$RUN_DIR" ] && [ -d "$RUN_DIR" ] || {
    echo "FATAL: no run directory found. Set AIB_RUN_DIR." >&2; exit 1; }
[ -f "$RUN_DIR/checkpoint.pt" ] || {
    echo "FATAL: no checkpoint.pt in $RUN_DIR" >&2; exit 1; }
[ -x "$VENV/bin/python" ] || {
    echo "FATAL: no environment at $VENV. Run run_overnight.sh first." >&2; exit 1; }

case "$VENV" in *[Bb]oussole*) echo "FATAL: Boussole path."; exit 1 ;; esac

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$LOGS/posttrain-$STAMP.log"

if [ "${1:-}" = "--status" ]; then
    echo "run: $RUN_DIR"
    for s in verify evaluate generate plots export document attest; do
        f="$RUN_DIR/posttrain/$s.json"
        [ -f "$f" ] && echo "  $s: OK" || echo "  $s: not done"
    done
    exit 0
fi

# Detach, so a dropped desktop does not kill a long evaluation.
if [ "${AIB_DETACHED:-}" != "1" ]; then
    echo "Run:  $RUN_DIR"
    echo "Log:  $LOG"
    echo "Follow:  tail -f $LOG"
    echo "Status:  bash $0 --status"
    AIB_DETACHED=1 AIB_RUN_DIR="$RUN_DIR" setsid nohup bash "$0" "$@" \
        >>"$LOG" 2>&1 < /dev/null &
    disown || true
    sleep 2
    echo
    echo "Started (pid $!). Safe to close this window."
    exit 0
fi

echo "=== post-training evaluation, started $(date -u +%FT%TZ) ==="
echo "run=$RUN_DIR  repo=$REPO"

cd "$REPO"
export PYTHONPATH="$REPO"
export AIB_WORK="$WORK"
export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Dependencies the post-training stages need beyond the training ones.
"$VENV/bin/python" - <<'PYCHK' || "$VENV/bin/python" -m pip install --quiet \
        safetensors "transformers>=4.40,<5" matplotlib
import importlib.util, sys
missing = [m for m in ("safetensors", "transformers", "matplotlib")
           if importlib.util.find_spec(m) is None]
sys.exit(1 if missing else 0)
PYCHK

ARGS=(--run-dir "$RUN_DIR" --data-dir "$WORK/data")
[ -n "${AIB_TRUSTED_KEYS:-}" ] && ARGS+=(--trusted-keys "$AIB_TRUSTED_KEYS")
[ -n "${AIB_CHECKPOINT_SHA256:-}" ] && ARGS+=(--checkpoint-sha256 "$AIB_CHECKPOINT_SHA256")

if ! "$VENV/bin/python" -m research.posttrain.pipeline all "${ARGS[@]}"; then
    echo
    echo "!!! post-training evaluation failed. Artefacts under"
    echo "!!! $RUN_DIR/posttrain/ show which stages completed."
    exit 1
fi

echo
echo "=== finished $(date -u +%FT%TZ) ==="
echo "Outputs in $RUN_DIR/posttrain/:"
ls -1 "$RUN_DIR/posttrain/" | sed 's/^/  /'
echo
echo "Nothing was published. The Hugging Face export is a local directory."
