#!/usr/bin/env bash
# Run the already-built Release app on a paired, unlocked physical iPhone.
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
if [[ "$(uname -s)" != Darwin || $# -lt 1 ]]; then
  echo 'On Mac: bash scripts/native_benchmark_ios.sh DEVICE_NAME [et-fp32,et-int8] [3]' >&2
  exit 1
fi
device="$1"
presets="${2:-et-fp32,et-int8}"
repeats="${3:-3}"
extra_args=("${@:4}")
app_path="${VOICELAB_APP_PATH:-$project_root/artifacts/DerivedData/Build/Products/Release-iphoneos/VoiceLab.app}"
test -d "$app_path" || { echo 'Build/sign the Release iOS app in Xcode first.' >&2; exit 1; }
bundle_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app_path/Info.plist")"
mkdir -p artifacts
console_file="$project_root/artifacts/native-ios-console.log"
if [[ "${VOICELAB_SKIP_INSTALL:-0}" != 1 ]]; then
  xcrun devicectl device install app --device "$device" "$app_path"
fi
xcrun devicectl device process launch --device "$device" --terminate-existing --console \
  "$bundle_id" -- --benchmark-presets "$presets" --benchmark-repeats "$repeats" "${extra_args[@]}" --benchmark-exit \
  | tee "$console_file"
session_id="$(python3 - "$console_file" <<'PY'
from pathlib import PurePosixPath, Path
import re
import sys
log = Path(sys.argv[1]).read_text()
errors = [line for line in log.splitlines() if line.startswith('VOICELAB_ERROR=')]
paths = [line.removeprefix('VOICELAB_REPORT=') for line in log.splitlines() if line.startswith('VOICELAB_REPORT=')]
if errors or len(paths) != 1 or 'VOICELAB_COMPLETE=' not in log:
    raise SystemExit('Benchmark failed; see artifacts/native-ios-console.log')
session = PurePosixPath(paths[0]).parent.name
if not re.fullmatch(r'[A-Za-z0-9-]+', session):
    raise SystemExit('Unexpected session identifier')
print(session)
PY
)"
destination="$project_root/artifacts/native-ios/$session_id"
test ! -e "$destination" || { echo "Destination already exists: $destination" >&2; exit 1; }
mkdir -p "$(dirname "$destination")"
xcrun devicectl device copy from --device "$device" \
  --domain-type appDataContainer --domain-identifier "$bundle_id" \
  --source "Documents/VoiceLab/$session_id" --destination "$destination"
echo "Saved native benchmark: $destination"
