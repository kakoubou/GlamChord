#!/usr/bin/env bash
# Build everything GlamChord needs inside the project directory. Safe to re-run.
# The real work lives in src/glamchord/setup_env.py and is driven by config/vendor.yaml.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Read env_paths and env_values from config/default.yaml so caches stay inside the project from the first uv call.
while read -r kind key value; do
  if [ "$kind" = P ]; then export "$key=$ROOT/$value"; else export "$key=$value"; fi
done < <(awk '
  /^env_paths:/ {kind="P"; next}
  /^env_values:/ {kind="V"; next}
  /^[^ #]/ {kind=""}
  kind != "" && /^  [A-Z_]+:/ {k=$1; sub(":","",k); v=$2; gsub(/"/,"",v); print kind, k, v}
' config/default.yaml)

uv python install --no-bin "$(cat .python-version)"
uv venv --allow-existing --python "$(cat .python-version)" .venv
uv sync
uv run python -m glamchord.setup_env "$@"
