#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
if [[ "$(uname -s)" != Darwin ]]; then
  echo 'Run this script on the Mac with the built VoiceLab.app.' >&2
  exit 1
fi
app_path="${VOICELAB_APP_PATH:-$project_root/artifacts/DerivedData/Build/Products/Release/VoiceLab.app}"
presets="${1:-et-fp32,et-int8}"
repeats="${2:-3}"
extra_args=("${@:3}")
mkdir -p artifacts
stdout_file="$project_root/artifacts/native-mac-stdout.log"
stderr_file="$project_root/artifacts/native-mac-stderr.log"
test -d "$app_path" || { echo 'Build VoiceLab first: bash scripts/mlx_mac.sh' >&2; exit 1; }
pkill -x VoiceLab 2>/dev/null || true
# Launch Services appends to these files; each invocation needs fresh markers.
: > "$stdout_file"
: > "$stderr_file"
caffeinate -i open -n -W --stdout "$stdout_file" --stderr "$stderr_file" "$app_path" \
  --args --benchmark-presets "$presets" --benchmark-repeats "$repeats" "${extra_args[@]}" --benchmark-exit
python3 - "$stdout_file" "$project_root/artifacts/native-mac" <<'PY'
from pathlib import Path
import json
import shutil
import sys
log = Path(sys.argv[1]).read_text()
print(log)
errors = [line for line in log.splitlines() if line.startswith('VOICELAB_ERROR=')]
paths = [line.removeprefix('VOICELAB_REPORT=') for line in log.splitlines() if line.startswith('VOICELAB_REPORT=')]
if errors or len(paths) != 1 or 'VOICELAB_COMPLETE=' not in log:
    raise SystemExit('Benchmark failed; see artifacts/native-mac-stdout.log and native-mac-stderr.log')
source = Path(paths[0]).parent
report = json.loads((source / 'results.json').read_text())
destination = Path(sys.argv[2]) / report['sessionID']
destination.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(source, destination)
print('Saved native benchmark:', destination)
PY
