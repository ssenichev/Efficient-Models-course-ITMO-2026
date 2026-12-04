#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../apple"
if [[ "$(uname -s)" != Darwin ]]; then
  echo 'Run this on the Mac with Xcode.' >&2
  exit 1
fi
if ! command -v xcodegen >/dev/null; then
  echo 'Install the project generator first: brew install xcodegen' >&2
  exit 1
fi
python3 ../scripts/preserve_apple_signing.py
xcodegen generate
bash ../scripts/restore_swift_lock.sh
open VoiceLab.xcodeproj
