#!/usr/bin/env bash
# Optional original eager CPU / MPS references; run after the native app matrix.
set -euo pipefail
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export PYTORCH_ENABLE_MPS_FALLBACK=0
cd "$(dirname "$0")/.."
[[ "$(uname -s)" == Darwin ]] || { echo 'Run on Apple Silicon Mac' >&2; exit 1; }
mkdir -p artifacts/pytorch-native
if [[ -n "${VOICELAB_WAIT_PID:-}" ]]; then
  while kill -0 "$VOICELAB_WAIT_PID" 2>/dev/null; do sleep 10; done
fi
if [[ ! -x artifacts/pytorch-venv/bin/python ]]; then
  uv venv artifacts/pytorch-venv --python 3.11
fi
uv pip install --python artifacts/pytorch-venv/bin/python -r scripts/requirements-pytorch-mac.txt
uv pip freeze --python artifacts/pytorch-venv/bin/python >artifacts/pytorch-native/environment.txt
python3 executorch/voicelab_et/assets.py --output artifacts/et-source
for device in mps cpu; do
  if caffeinate -i artifacts/pytorch-venv/bin/python scripts/benchmark_pytorch_mac.py \
      --device "$device" --limit 3 --repeats 1 >"artifacts/pytorch-native/smoke-$device.log" 2>&1; then
    caffeinate -i artifacts/pytorch-venv/bin/python scripts/benchmark_pytorch_mac.py \
      --device "$device" --repeats 5 >"artifacts/pytorch-native/full-$device.log" 2>&1 || true
  else
    echo "PyTorch $device smoke failed; see artifacts/pytorch-native/smoke-$device.log" >&2
  fi
  sleep 10
done
