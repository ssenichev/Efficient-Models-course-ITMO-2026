#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root/executorch"
command -v uv >/dev/null || { echo 'Install uv first: brew install uv (macOS), then rerun this script.' >&2; exit 1; }
mkdir -p "$project_root/artifacts/et-tmp"
# Some Linux environments mount /tmp noexec; phonemizer loads a temporary shared library.
export TMPDIR="$project_root/artifacts/et-tmp"
uv sync --frozen
uv run --frozen python -m voicelab_et.assets --output "$project_root/artifacts/et-source"
uv run --frozen python -m voicelab_et.export --assets "$project_root/artifacts/et-source" \
  --output "$project_root/artifacts/VoiceLabET" --precision both "$@"
uv run --frozen python -m voicelab_et.verify_bundle "$project_root/artifacts/VoiceLabET"
echo "FP32/INT8 bundle ready. Install it with: bash scripts/install_et_assets.sh"
