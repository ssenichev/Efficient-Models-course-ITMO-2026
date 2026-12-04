#!/usr/bin/env bash
# Preload only VoiceLab's own model cache; downloads are excluded from performance runs.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
cd "$(dirname "$0")/.."
device="${1:-seniichev}"
app=artifacts/DerivedData/Build/Products/Release-iphoneos/VoiceLab.app
bundle_id="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Info.plist")"
xcrun devicectl device install app --device "$device" "$app"
cache_root="$HOME/.cache/huggingface/hub/mlx-audio"
for model in mlx-community_Kokoro-82M-bf16 voicelab_Kokoro-82M-fp16 mlx-community_Kokoro-82M-8bit mlx-community_Kokoro-82M-4bit; do
  echo "PRELOAD $model"
  xcrun devicectl device copy to --device "$device" --domain-type appDataContainer \
    --domain-identifier "$bundle_id" --source "$cache_root/$model" \
    --destination "Library/Caches/huggingface/hub/mlx-audio/$model"
done
echo VOICELAB_PRELOAD_COMPLETE
python3 scripts/performance_matrix.py ios --device "$device" --skip-install --cooldown 10
