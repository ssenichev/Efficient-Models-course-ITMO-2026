#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source_bundle="${1:-$project_root/artifacts/VoiceLabET}"
destination="$project_root/apple/Resources/ExecuTorch"
command -v python3 >/dev/null || { echo 'python3 is required to verify artifact hashes.' >&2; exit 1; }
python3 "$project_root/executorch/voicelab_et/verify_bundle.py" "$source_bundle"
mkdir -p "$destination"
cp "$source_bundle/manifest.json" "$source_bundle/config.json" "$destination/"
cp "$source_bundle/LICENSE" "$source_bundle/NOTICE.md" "$destination/"
mkdir -p "$destination/voices" "$destination/fp32" "$destination/int8"
cp "$source_bundle/voices/af_heart.bin" "$destination/voices/"
for precision in fp32 int8; do
  cp "$source_bundle/$precision/kokoro.pte" "$source_bundle/$precision/metadata.json" "$destination/$precision/"
done
echo "Installed FP32 and INT8 models into $destination"
echo 'Mac: bash scripts/mlx_mac.sh'
echo 'iPhone: bash scripts/mlx_open_xcode.sh'
