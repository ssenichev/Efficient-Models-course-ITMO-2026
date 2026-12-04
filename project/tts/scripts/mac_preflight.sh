#!/usr/bin/env bash
set -euo pipefail
if [[ "$(uname -s)" != Darwin ]]; then
  echo 'Run this script natively on the Mac used for benchmarks.' >&2
  exit 1
fi
mkdir -p artifacts
sw_vers > artifacts/macos.txt
system_profiler SPHardwareDataType SPDisplaysDataType > artifacts/mac-hardware-private.txt
xcodebuild -version > artifacts/xcode.txt
xcrun devicectl list devices > artifacts/ios-devices-private.txt
echo 'Saved preflight to artifacts/. Hardware and device files may contain serial numbers; keep them local.'
