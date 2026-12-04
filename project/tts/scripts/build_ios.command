#!/usr/bin/env bash
# Open this file in macOS Terminal when remote codesign cannot use login keychain.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_root"
mkdir -p artifacts
status_file="$project_root/artifacts/ios-gui-build.status"
trap 'build_status=$?; printf "%s\n" "$build_status" > "$status_file"' EXIT
rm -f "$status_file"
echo 'Building VoiceLab Release for iPhone. Allow codesign if macOS asks.'
xcodebuild -project apple/VoiceLab.xcodeproj -scheme VoiceLab -configuration Release \
  -destination 'generic/platform=iOS' -derivedDataPath artifacts/DerivedData \
  -allowProvisioningUpdates build 2>&1 | tee artifacts/executorch-ios-gui-build.log
