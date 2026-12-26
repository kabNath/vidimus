#!/usr/bin/env bash
# Build a locally identifiable candidate wheel. Does not publish anything.
#
# WHY A LOCAL VERSION SUFFIX. The working tree and the commit pinned by Spec
# Conformance both declare 0.1.0a3. Two different artefacts under one version
# string is a trap: `pip install vidimus==0.1.0a3` resolves to whichever index
# answers first, `pip freeze` shows the same line for both, and an environment
# cannot report which one it has. PEP 440 reserves the `+local` suffix for
# exactly this, and PyPI refuses to accept a version carrying one -- so a
# candidate built this way cannot be published by accident.
#
# The repository is NOT modified. The tree is copied, the version is rewritten
# in the copy, and the build runs from there.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

if [ -n "$(git status --porcelain)" ]; then
  echo "refusing to build a candidate from a dirty tree: the artefact would" >&2
  echo "carry a commit SHA that does not describe its contents." >&2
  git status --short >&2
  exit 1
fi

SHA_FULL="$(git rev-parse HEAD)"
SHA_SHORT="$(git rev-parse --short HEAD)"
BASE_VERSION="$(grep -oP '(?<=^__version__ = ")[^"]+' src/vidimus/_version.py)"
LOCAL_VERSION="${BASE_VERSION}+g${SHA_SHORT}"
OUT="${1:-/tmp/vidimus-candidate}"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
git archive HEAD | tar -x -C "$STAGE"

sed -i "s|^__version__ = \"${BASE_VERSION}\"|__version__ = \"${LOCAL_VERSION}\"|" \
  "$STAGE/src/vidimus/_version.py"
sed -i "0,/^version = \"${BASE_VERSION}\"/s||version = \"${LOCAL_VERSION}\"|" \
  "$STAGE/pyproject.toml"

rm -rf "$OUT"; mkdir -p "$OUT"
python -m build --outdir "$OUT" "$STAGE" >/dev/null

{
  echo "{"
  echo "  \"schema\": \"vidimus.candidate-build.v1\","
  echo "  \"source_commit\": \"${SHA_FULL}\","
  echo "  \"base_version\": \"${BASE_VERSION}\","
  echo "  \"candidate_version\": \"${LOCAL_VERSION}\","
  echo "  \"publishable\": false,"
  echo "  \"publishable_reason\": \"PyPI rejects local version identifiers; this artefact cannot be uploaded\","
  echo "  \"artefacts\": ["
  first=1
  for f in "$OUT"/*.whl "$OUT"/*.tar.gz; do
    [ -e "$f" ] || continue
    [ $first -eq 0 ] && echo ","
    first=0
    printf '    {"name": "%s", "sha256": "%s", "bytes": %s}' \
      "$(basename "$f")" "$(sha256sum "$f" | cut -d' ' -f1)" "$(stat -c%s "$f")"
  done
  echo ""
  echo "  ],"
  echo "  \"built_at\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\","
  echo "  \"attests\": [\"these artefacts were built from the named commit with a clean tree\"],"
  echo "  \"does_not_attest\": ["
  echo "    \"that the code is correct, only which commit it came from\","
  echo "    \"that it is approved for publication\""
  echo "  ]"
  echo "}"
} > "$OUT/CANDIDATE.json"

echo "candidate ${LOCAL_VERSION} from ${SHA_SHORT}"
cat "$OUT/CANDIDATE.json"
