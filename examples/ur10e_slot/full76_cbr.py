"""Prepare a verified OpenPI full76 checkpoint for CBR's stock HTTP server."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import checkpoint

DELTA = "full76.safetensors"


def sha256(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def convert(model, base, target):
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    delta = {}
    adapters = 0
    with safe_open(str(model), framework="pt") as src, safe_open(str(base), framework="pt") as original:
        keys = src.keys()
        for key in keys:
            dest = key
            tensor = src.get_tensor(key)
            if key.endswith((".down.weight", ".up.weight")):
                dest = key.replace(".down.weight", ".lora_A.weight").replace(".up.weight", ".lora_B.weight")
                adapters += 1
            elif key.startswith("paligemma_with_expert.paligemma.") or ".gemma_expert.lm_head." in key:
                # Preserve even frozen layers if this export differs from the local PI0.5 base.
                reference = original.get_tensor(key.replace(".base.", "."))
                if torch.equal(tensor, reference.to(tensor.dtype)):
                    continue
            delta[dest] = tensor
        if adapters != 470:
            raise ValueError(f"Expected 235 LoRA pairs, got {adapters} tensors")
        save_file(delta, str(target))
    print(f"CBR overlay: {len(delta)} tensors including {adapters // 2} LoRA pairs", file=sys.stderr)


def prepare(source, base, cache):
    if checkpoint.resolve(source) != checkpoint.FULL76_CONFIG:
        raise ValueError("Expected an OpenPI yellow-block full76 checkpoint")
    model = source / "model.safetensors"
    norm = source / "assets" / checkpoint.FULL76_ASSET / "norm_stats.json"
    files = [model, source / "metadata.pt", norm]
    sums = dict(line.split(maxsplit=1)[::-1] for line in (source / "SHA256SUMS").read_text().splitlines() if line)
    # Invalidate the local conversion if source files or the base model are replaced.
    stamp = [(str(p), p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ctime_ns) for p in [*files, base]]
    signature = hashlib.sha256(json.dumps([sums, stamp, 1]).encode()).hexdigest()
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / signature
    if output.is_dir():
        expected = json.loads((output / "checksums.json").read_text())
        for name in [DELTA, "norm_stats.json", "config.json"]:
            if sha256(output / name) != expected[name]:
                raise ValueError(f"Invalid CBR cache: {output / name}")
        return output

    for file in files:
        if sha256(file) != sums[str(file.relative_to(source))]:
            raise ValueError(f"Checksum mismatch: {file}")
    config = {
        "experiment_name": checkpoint.FULL76_CONFIG,
        "source_checkpoint": str(source),
        "source_sha256": sums[model.name],
        "base_weights": str(base),
        "task_prompt": checkpoint.CBR_PROMPT,
        "action_horizon": 50,
        "rtc_max_delay": 15,
        "vlm_lora_r": 16,
        "vlm_lora_alpha": 32.0,
        "vlm_lora_dropout": 0.05,
    }
    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        convert(model, base, folder / DELTA)
        (folder / "norm_stats.json").write_bytes(norm.read_bytes())
        (folder / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
        hashes = {path.name: sha256(path) for path in folder.iterdir()}
        (folder / "checksums.json").write_text(json.dumps(hashes))
        folder.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache" / "ur10e-cbr-full76")
    args = parser.parse_args()
    print(prepare(args.source.resolve(), args.base.resolve(), args.cache))
