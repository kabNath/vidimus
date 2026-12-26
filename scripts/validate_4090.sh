#!/usr/bin/env bash
# Project 1 — everything that needs the university RTX 4090, in one run.
#
#   VENV=/path/to/project1-env bash scripts/validate_4090.sh
#   VENV=/path/to/project1-env bash scripts/validate_4090.sh --with-bundles ~/bundles
#
# POINT `VENV` AT THE EXISTING PROJECT 1 ENVIRONMENT. torch is not declared as an
# extra of this package — it was installed by hand for the B3..B8 runs — so a
# freshly created virtualenv has no torch and every GPU step below would fail
# for the wrong reason. The script checks for torch explicitly and says so
# rather than reporting a broken GPU.
#
# WHAT IT DOES NOT DO. It never relaunches pre-training, never writes to an
# existing B4 receipt, and never pushes, merges, tags or publishes. The only
# files it creates are a new log directory and, for the rebaseline stage, a new
# b4_baseline.json beside the receipt it reads. Every other step is read-only.
#
# Run it from the vidimus clone. It reports a summary table at the end and exits
# non-zero if any step failed, so the whole thing can be judged from one line.
set -uo pipefail

# ---------------------------------------------------------------- settings --
VIDIMUS="${VIDIMUS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
SPECCONF="${SPECCONF:-$(cd "$VIDIMUS/../spec-conformance-agentic" 2>/dev/null && pwd || echo "")}"
VENV="${VENV:-$VIDIMUS/.venv}"
# The B4 run whose majority baseline is recomputed. Override if it moved.
B4_RUN="${B4_RUN:-/mnt/d/ai-assurance-bench/advanced/manual-20261222T054307Z}"
LOGDIR="${LOGDIR:-$VIDIMUS/.validation/$(date -u +%Y%m%dT%H%M%SZ)}"
BUNDLE_DIR=""
[[ "${1:-}" == "--with-bundles" ]] && BUNDLE_DIR="${2:?--with-bundles needs a directory}"

mkdir -p "$LOGDIR"
declare -a NAMES=() RESULTS=() MISMATCH=()
step() {                       # step <name> <command...>
  local name="$1"; shift
  local log="$LOGDIR/$(echo "$name" | tr ' /' '__').log"
  printf '\n\033[1m==> %s\033[0m\n' "$name"
  if "$@" >"$log" 2>&1; then
    NAMES+=("$name"); RESULTS+=("ok"); tail -n 3 "$log"
  else
    NAMES+=("$name"); RESULTS+=("FAILED"); echo "--- last 20 lines of $log ---"; tail -n 20 "$log"
  fi
}
declare -a REASONS=()
# A pytest run whose CUDA tests SKIP exits 0. Reporting that as "ok" would be
# precisely the claim this project refuses to make: validated on hardware it
# never ran on. This downgrades such a step after the fact.
demote_if_skipped_for_cuda() {
  local name="$1" log="$LOGDIR/$(echo "$1" | tr ' /' '__').log"
  grep -q "no CUDA device" "$log" 2>/dev/null || return 0
  local i
  for i in "${!NAMES[@]}"; do
    if [[ "${NAMES[$i]}" == "$name" ]]; then
      RESULTS[$i]="FAILED"
      REASONS+=("$name: the CUDA tests SKIPPED instead of running — a skip is not a pass")
    fi
  done
  printf '\033[1mThe CUDA tests skipped rather than ran. A skip is not a pass.\033[0m\n'
}
skip() { NAMES+=("$1"); RESULTS+=("skipped"); REASONS+=("$1: $2"); printf '\n\033[1m==> %s\033[0m\n(skipped: %s)\n' "$1" "$2"; }

echo "vidimus:          $VIDIMUS"
echo "spec-conformance: ${SPECCONF:-<not found>}"
echo "logs:             $LOGDIR"

# ------------------------------------------------------- 1. import bundles --
# Incremental bundles: each needs its base commit present, so fetch origin
# first. Nothing is merged here — the branches are made available AND CHECKED
# OUT, which is the point: fetching alone leaves the clone on whatever branch it
# was on, and every step below would then validate that branch instead. An
# earlier version of this script did exactly that, so the whole run could have
# reported a clean main while the imported work went untested.
VIDIMUS_BRANCH="${VIDIMUS_BRANCH:-feat/run-manifest}"
SPECCONF_BRANCH="${SPECCONF_BRANCH:-feat/vidimus-dedup}"

checkout_branch() {                 # checkout_branch <repo> <branch> <label>
  local repo="$1" branch="$2" label="$3"
  if [[ -n "$(git -C "$repo" status --porcelain)" ]]; then
    echo "$repo has uncommitted changes; refusing to switch branches."
    echo "Commit or stash them, then re-run. Nothing was changed."
    return 1
  fi
  git -C "$repo" checkout "$branch" || return 1
  echo "$label now at $(git -C "$repo" rev-parse --short HEAD) on $(git -C "$repo" rev-parse --abbrev-ref HEAD)"
}

if [[ -n "$BUNDLE_DIR" ]]; then
  vb=$(ls "$BUNDLE_DIR"/vidimus-cumulative-*.bundle 2>/dev/null | sort | tail -1)
  sb=$(ls "$BUNDLE_DIR"/spec-conformance-cumulative-*.bundle 2>/dev/null | sort | tail -1)
  if [[ -n "$vb" ]]; then
    step "bundle: verify vidimus"  git -C "$VIDIMUS" bundle verify "$vb"
    step "bundle: fetch vidimus"   git -C "$VIDIMUS" fetch "$vb" \
      'refs/heads/feat/run-manifest:refs/heads/feat/run-manifest' \
      'refs/heads/chore/release-tag-version-guard:refs/heads/chore/release-tag-version-guard'
    step "bundle: check out $VIDIMUS_BRANCH" checkout_branch "$VIDIMUS" "$VIDIMUS_BRANCH" "vidimus"
  else skip "bundle: vidimus" "no vidimus-cumulative-*.bundle in $BUNDLE_DIR"; fi
  if [[ -n "$sb" && -n "$SPECCONF" ]]; then
    step "bundle: verify spec-conformance" git -C "$SPECCONF" bundle verify "$sb"
    step "bundle: fetch spec-conformance"  git -C "$SPECCONF" fetch "$sb" \
      'refs/heads/feat/vidimus-dedup:refs/heads/feat/vidimus-dedup'
    step "bundle: check out $SPECCONF_BRANCH" checkout_branch "$SPECCONF" "$SPECCONF_BRANCH" "spec-conformance"
  else skip "bundle: spec-conformance" "no bundle, or the clone was not found"; fi
fi

# Whatever route got us here, say exactly what is about to be validated. A run
# that silently tested main is worse than a run that failed.
echo
echo "about to validate:"
for pair in "vidimus:$VIDIMUS:$VIDIMUS_BRANCH" "spec-conformance:${SPECCONF:-}:$SPECCONF_BRANCH"; do
  name="${pair%%:*}"; rest="${pair#*:}"; repo="${rest%%:*}"; want="${rest#*:}"
  [[ -z "$repo" ]] && { echo "  $name: clone not found"; continue; }
  at=$(git -C "$repo" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "?")
  sha=$(git -C "$repo" rev-parse --short HEAD 2>/dev/null || echo "?")
  if [[ "$at" == "$want" ]]; then
    echo "  $name: $at @ $sha"
  else
    echo "  $name: $at @ $sha   <-- NOT $want"
    MISMATCH+=("$name is on '$at', not '$want'")
  fi
done

# --------------------------------------------------------- 2. environment --
if [[ ! -x "$VENV/bin/python" ]]; then
  echo "No interpreter at $VENV/bin/python."
  echo "Set VENV to the Project 1 environment that already has torch, e.g."
  echo "  VENV=\$HOME/project1-env bash scripts/validate_4090.sh"
  echo "Creating a fresh one here would give you an environment without torch,"
  echo "and every GPU step would then fail for the wrong reason."
  exit 2
fi
step "install vidimus[dev,otel] (editable)" "$VENV/bin/pip" install -q -e "$VIDIMUS[dev,otel]"

# One check, three separate findings: which interpreter, whether torch is there
# at all, and whether it can actually see the card. Reporting them together is
# what keeps "no torch in this venv" from being read as "the GPU is broken".
HAVE_TORCH=no
step "environment: interpreter, torch and CUDA" "$VENV/bin/python" - <<'PY'
import sys
print("python:", sys.executable)
try:
    import torch
except ModuleNotFoundError:
    sys.exit("torch is NOT installed in this environment. This is the wrong venv, "
             "not a broken GPU: point VENV at the Project 1 environment used for "
             "the B3..B8 runs, which already has torch.")
print("torch", torch.__version__, "| cuda build", torch.version.cuda)
if not torch.cuda.is_available():
    sys.exit("torch is installed but CUDA is NOT available. The GPU steps would "
             "silently run on CPU, which is exactly the confusion this project "
             "refuses to make. Fix the driver or the torch build first.")
print("device:", torch.cuda.get_device_name(0))
free, total = torch.cuda.mem_get_info()
print(f"memory: {free/2**30:.1f} GiB free of {total/2**30:.1f} GiB")
PY
"$VENV/bin/python" -c "import torch" 2>/dev/null && HAVE_TORCH=yes

# ----------------------------------------------------- 3. the CPU gates too --
# Run them here as well: a clean import of the bundles is worth confirming on
# the machine that will do the merging, not only where the commits were made.
step "ruff check"   "$VENV/bin/ruff" check --no-cache "$VIDIMUS/src" "$VIDIMUS/tests"
step "ruff format"  "$VENV/bin/ruff" format --no-cache --check "$VIDIMUS/src" "$VIDIMUS/tests"
step "mypy strict"  "$VENV/bin/python" -m mypy "$VIDIMUS/src/vidimus"
step "library suite" "$VENV/bin/python" -m pytest -q "$VIDIMUS/tests" -p no:cacheprovider
step "node verifier" node "$VIDIMUS/verifier/test.mjs"

# ------------------------------------------------------------ 4. GPU tests --
# The five tests that skip without CUDA. This is the whole point of the run:
# until they execute here, no GPU claim in the register is verified.
if [[ "$HAVE_TORCH" == "yes" ]]; then
  step "the 5 CUDA device tests" "$VENV/bin/python" -m pytest -q \
    "$VIDIMUS/research/tests/test_adapt_device.py" -p no:cacheprovider -rs
  step "full research suite on GPU" "$VENV/bin/python" -m pytest -q \
    "$VIDIMUS/research/tests" -p no:cacheprovider -rs
  demote_if_skipped_for_cuda "the 5 CUDA device tests"
  demote_if_skipped_for_cuda "full research suite on GPU"
else
  skip "the 5 CUDA device tests"  "no torch in \$VENV — see the environment step"
  skip "full research suite on GPU" "no torch in \$VENV — see the environment step"
fi

# ------------------------------------- 5. the honest B4 baseline, no training --
# Recomputes the majority baseline from TRAINING labels on the existing B4 run.
# cmd_rebaseline reads b4.json, never writes it, re-checks its digest, and
# refuses outright if the sample size or seed differ from the original run.
if [[ "$HAVE_TORCH" == "yes" && -d "$B4_RUN" && -f "$B4_RUN/b4.json" ]]; then
  step "B4 rebaseline (reads b4.json, writes b4_baseline.json)" \
    env PYTHONPATH="$VIDIMUS" "$VENV/bin/python" -m research.adapt.pipeline rebaseline \
      --base-run "$B4_RUN" --out "$B4_RUN" --seed 1234 --score-items 200
else
  skip "B4 rebaseline" "no b4.json at $B4_RUN — set B4_RUN to the right run directory"
fi

# ------------------------------------------------------------- 6. sidecar --
if [[ -n "$SPECCONF" ]]; then
  step "sidecar preflight" "$VENV/bin/python" "$SPECCONF/vidimus-svc/preflight.py"
  step "sidecar suite"     "$VENV/bin/python" -m pytest -q "$SPECCONF/vidimus-svc" -p no:cacheprovider
else
  skip "sidecar" "spec-conformance clone not found next to the vidimus clone"
fi

# -------------------------------------------------------------- 7. summary --
printf '\n\033[1m================ SUMMARY ================\033[0m\n'
fail=0
if (( ${#MISMATCH[@]} )); then
  # Not a warning. If the wrong branch was validated, every "ok" below is about
  # the wrong code, which is worse than a plain failure because it looks fine.
  printf '\033[1mWRONG BRANCH VALIDATED:\033[0m\n'
  for m in "${MISMATCH[@]}"; do printf '  %s\n' "$m"; done
  printf '  Check out the right branch (or pass --with-bundles, or set\n'
  printf '  VIDIMUS_BRANCH / SPECCONF_BRANCH) and run again. Results below are\n'
  printf '  about whatever was checked out, not the imported work.\n\n'
  fail=$(( fail + ${#MISMATCH[@]} ))
fi
for i in "${!NAMES[@]}"; do
  printf '  %-8s %s\n' "${RESULTS[$i]}" "${NAMES[$i]}"
  [[ "${RESULTS[$i]}" == "FAILED" ]] && fail=$((fail+1))
done
if (( ${#REASONS[@]} )); then
  printf '\nskipped, and why:\n'
  for r in "${REASONS[@]}"; do printf '  %s\n' "$r"; done
fi
printf '\nlogs in %s\n' "$LOGDIR"
if (( fail )); then
  printf '\033[1m%d step(s) failed.\033[0m Nothing was merged, tagged or published.\n' "$fail"
else
  printf 'All steps that could run here passed. Nothing was merged, tagged or published.\n'
fi
printf 'Pre-training was NOT relaunched and no existing receipt was modified.\n'
exit $(( fail > 0 ))
