# Third-party adaptation

`voicelab_et/model.py`, `rolled_lstm.py`, and parts of `quant.py` are adapted
from the source published by lee-futo under Apache-2.0 at:
https://huggingface.co/lee-futo/Kokoro-82M-executorch/tree/2cbd639c9297983f201c8a1eb3300c786ca977f6/export

The license is preserved in Kokoro-ExecuTorch-LICENSE. Model weights are from
hexgrad/Kokoro-82M (Apache-2.0); source revision is pinned in assets.py.

Local changes: relative imports; remove optional GPTQ code and its external
repository dependency. Export orchestration, package manifests, runtime,
validation, Apple integration, and command-line workflows are our project code.
RTN INT8 uses the upstream Conv1d-to-Conv2d rewrite and PT2E dynamic quantizer.
Upstream performance/quality claims are not our measured results.
