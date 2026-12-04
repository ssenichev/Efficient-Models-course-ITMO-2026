#!/usr/bin/env bash
# Compatibility entry point: current priority is the native MLX app.
set -euo pipefail
exec bash "$(dirname "$0")/mlx_mac.sh" "$@"
