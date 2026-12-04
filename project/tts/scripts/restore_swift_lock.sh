#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
destination="$project_root/apple/VoiceLab.xcodeproj/project.xcworkspace/xcshareddata/swiftpm"
mkdir -p "$destination"
cp "$project_root/apple/Dependencies/Package.resolved" "$destination/Package.resolved"
