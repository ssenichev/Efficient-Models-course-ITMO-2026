"""Verify the complete local FP32/INT8 bundle using only the Python standard library."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schemaVersion"] != 1 or manifest["runtimeVersion"] != "1.5.0" or manifest["backend"] != "XNNPACK CPU":
        raise ValueError("Unsupported artifact manifest")
    files = dict(manifest["files"])
    for precision in ("fp32", "int8"):
        variant = manifest["variants"][precision]
        files[variant["path"]] = variant["sha256"]
        metadata = json.loads((root / precision / "metadata.json").read_text())
        if metadata != variant["quantization"] or metadata["validation"]["status"] != "passed":
            raise ValueError(f"Missing verification or inconsistent metadata: {precision}")
        if precision == "int8" and not (metadata["predictInt8WeightTensors"] > 0 and metadata["vocodeInt8WeightTensors"] > 0):
            raise ValueError("INT8 conversion did not quantize both methods")
        if metadata["remainingQuantizedOpsOutsideXNNPACK"]:
            raise ValueError("Quantized operators outside XNNPACK")
        if not all(d["delegatedNodes"] > 0 for d in metadata["delegation"].values()):
            raise ValueError("Missing XNNPACK delegation")
    for relative, expected in files.items():
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Path escapes bundle")
        digest = hashlib.sha256()
        with path.open("rb") as f:
            while block := f.read(1024 * 1024):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f"SHA256 mismatch: {relative}")
    print(f"Verified FP32/INT8 XNNPACK bundle: {root}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    verify(parser.parse_args().bundle)
