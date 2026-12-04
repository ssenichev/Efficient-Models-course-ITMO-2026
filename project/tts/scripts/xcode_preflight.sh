#!/usr/bin/env bash
# Sourced by mlx_mac.sh. Selects Xcode only for this process; no global changes.
voicelab_check_xcode() {
  local selected_xcode_dir xcode_info swift_info swift_major swift_minor
  selected_xcode_dir="${DEVELOPER_DIR:-}"
  if [[ -z "$selected_xcode_dir" ]]; then
    selected_xcode_dir="$(xcode-select --print-path 2>/dev/null || true)"
    if [[ "$selected_xcode_dir" != *.app/Contents/Developer && -d /Applications/Xcode.app/Contents/Developer ]]; then
      selected_xcode_dir=/Applications/Xcode.app/Contents/Developer
      export DEVELOPER_DIR="$selected_xcode_dir"
      echo "Using Xcode for this build: $selected_xcode_dir"
    fi
  fi
  if [[ -z "$selected_xcode_dir" || "$selected_xcode_dir" == */CommandLineTools ]]; then
    echo "Active developer directory: ${selected_xcode_dir:-none}" >&2
    echo 'VoiceLab needs the full Xcode application; standalone Command Line Tools are insufficient.' >&2
    echo 'Install/open Xcode 26+ and finish its initial setup.' >&2
    echo 'If Xcode is elsewhere, run: DEVELOPER_DIR="/path/Xcode.app/Contents/Developer" bash scripts/mlx_mac.sh' >&2
    return 1
  fi
  if ! xcode_info="$(xcodebuild -version 2>&1)"; then
    echo "Developer directory: $selected_xcode_dir" >&2
    echo "$xcode_info" >&2
    echo 'Open the selected Xcode application and complete the setup it requests.' >&2
    return 1
  fi
  if ! swift_info="$(xcrun swift --version 2>&1)"; then
    echo "$swift_info" >&2
    return 1
  fi
  if [[ "$swift_info" =~ Swift[[:space:]]version[[:space:]]([0-9]+)\.([0-9]+) ]]; then
    swift_major="${BASH_REMATCH[1]}"
    swift_minor="${BASH_REMATCH[2]}"
    if (( swift_major < 6 || (swift_major == 6 && swift_minor < 2) )); then
      echo "$xcode_info" >&2
      echo "$swift_info" >&2
      echo 'The pinned MLX Audio package requires Swift 6.2+. Select Xcode 26 or newer.' >&2
      return 1
    fi
  else
    echo "Cannot identify Swift version: $swift_info" >&2
    return 1
  fi
}
voicelab_check_xcode
