#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
  echo 'Run this on your Apple Silicon Mac in a native arm64 terminal.' >&2
  exit 1
fi
if ! command -v xcodegen >/dev/null; then
  echo 'Install the project generator first: brew install xcodegen' >&2
  exit 1
fi
source scripts/xcode_preflight.sh
python3 scripts/preserve_apple_signing.py
mkdir -p artifacts
xcodebuild -version | tee artifacts/xcode-version.txt
xcrun swift --version | tee artifacts/swift-version.txt
sw_vers > artifacts/macos-version.txt
(
  cd apple
  xcodegen generate
)
bash scripts/restore_swift_lock.sh
xcodebuild -project apple/VoiceLab.xcodeproj -scheme VoiceLab \
  -configuration Release -destination 'platform=macOS,arch=arm64' \
  -derivedDataPath artifacts/DerivedData \
  CODE_SIGNING_ALLOWED=NO build 2>&1 | tee artifacts/mlx-mac-build.log
# Launch the newly built version, even if a previous VoiceLab is still running.
pkill -x VoiceLab 2>/dev/null || true
open artifacts/DerivedData/Build/Products/Release/VoiceLab.app
