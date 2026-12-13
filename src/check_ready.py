#!/usr/bin/env python3
"""Print what is ready for SESLM training and what is still blocking it.

Does not download, score a model, or update a weight.

    python3 src/check_ready.py
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prepare_v2

ROOT = prepare_v2.ROOT
MODELS = ("Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B", "Qwen3-8B")


def line(ok: bool, text: str) -> str:
    return f"[{'ready' if ok else 'blocked'}] {text}"


def main() -> int:
    v1_ok, v1_message = prepare_v2.v1_hash_ok()
    v2_hash = prepare_v2.V2_BENCH / "HASHES.txt"
    v2_ok = v2_hash.exists()
    if v2_ok:
        mismatch = []
        for raw in v2_hash.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            digest, name = raw.split()
            path = prepare_v2.V2_BENCH / name
            if not path.exists() or prepare_v2.layer_a.sha256_file(path) != digest:
                mismatch.append(name)
        if mismatch:
            v2_ok = False
            v2_message = "v2 hash mismatch: " + ", ".join(mismatch)
        else:
            v2_message = f"v2 hash matches ({v2_hash.relative_to(ROOT)})"
    else:
        v2_message = "v2 hash is not written. Run python3 src/prepare_v2.py"
    weights = []
    for name in MODELS:
        config = ROOT / "models" / name / "config.json"
        weights.append(config.exists())
    weights_ok = all(weights)
    szfreq_ok = prepare_v2.szfreq_training_allowed()
    gpu = shutil.which("nvidia-smi") is not None
    layer_b = ROOT / "data" / "epi_bench" / "layer_b"
    layer_b_files = [path for path in layer_b.rglob("*") if path.is_file()] if layer_b.exists() else []
    print(line(v1_ok, v1_message))
    print(line(v2_ok, v2_message))
    print(line(weights_ok, "Qwen3 0.6B, 1.7B, 4B, and 8B configs are under models/" if weights_ok else "a Qwen3 config is missing"))
    print(line(not layer_b_files, "Layer B is empty" if not layer_b_files else "Layer B has files; it stays empty until an epileptologist"))
    print(line(szfreq_ok, "SZFreqExtract training is allowed by the license log" if szfreq_ok else "SZFreqExtract has no training license row. Swansea frequency can still be used"))
    print(line(gpu, "nvidia-smi is on PATH" if gpu else "no NVIDIA GPU tool on this machine. Phase 3 and QLoRA wait"))
    print("Recipe, when a GPU and the v2 hash both exist: rank 16, alpha 32, seven projection matrices,")
    print("learning rate chosen on v2 dev at 1.7B between 1e-4 and 2e-4, then frozen for the other sizes.")
    if v1_ok and v2_ok and weights_ok and not layer_b_files:
        print("Data preparation for the public text tasks is in place. Training itself is blocked without a GPU.")
        return 0
    print("Data preparation is not finished.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
