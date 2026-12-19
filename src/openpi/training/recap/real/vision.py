"""Cache fixed visual features from the dense OpenPI pi05_base_torch checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import safetensors
import torch
from torch.nn import functional

from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256

FEATURE_ID = "pi05-siglip-so400m-p14-224-2x2-v1"
FEATURE_SHAPE = (2, 4, 1152)
PREFIX = "paligemma_with_expert.paligemma.model.vision_tower."


def load_encoder(checkpoint, device):
    """Load only the vision tower. Match the OpenPI ViT config and mixed precision."""
    from transformers import CONFIG_MAPPING  # noqa: PLC0415
    from transformers.models.siglip.modeling_siglip import SiglipVisionModel  # noqa: PLC0415

    cfg = CONFIG_MAPPING["paligemma"]().vision_config
    cfg.intermediate_size = 4304
    cfg.projection_dim = 2048
    cfg.vision_use_head = False
    encoder = SiglipVisionModel(cfg)
    with safetensors.safe_open(checkpoint, framework="pt") as f:
        weights = {k[len(PREFIX) :]: f.get_tensor(k) for k in f.keys() if k.startswith(PREFIX)}  # noqa: SIM118 - safe_open exposes keys(), not __iter__.
        require(weights.keys() == encoder.state_dict().keys(), "expected dense pi05_base_torch SigLIP, not policy LoRA")
        encoder.load_state_dict(weights, strict=True)
    if torch.device(device).type == "cuda":
        encoder.bfloat16()
        encoder.vision_model.embeddings.float()
    return encoder.requires_grad_(requires_grad=False).to(device).eval()


@torch.no_grad()
def encode(encoder, images):
    """Use the same RGB letterbox as the policy and retain spatial information per view."""
    require(images.dtype == torch.uint8 and images.shape[1:] == (2, 168, 224, 3), "unexpected camera layout")
    x = images.flatten(0, 1).permute(0, 3, 1, 2)
    x = functional.pad(x.float(), (0, 0, 28, 28)) / 127.5 - 1.0
    tokens = encoder(pixel_values=x).last_hidden_state.float()
    require(tokens.shape[1:] == (256, 1152), "unexpected SigLIP output")
    # The first and last two patch rows contain only padding.
    pixels = tokens.reshape(len(x), 16, 16, 1152)[:, 2:14]
    return pixels.reshape(len(x), 2, 6, 2, 8, 1152).mean((2, 4)).reshape(len(images), *FEATURE_SHAPE)


def load_features(root, row, backbone_sha256=None):
    folder = root / row["name"]
    info = read_json(folder / "source.json")
    path = folder / "features.npy"
    require(
        info["encoder"] == FEATURE_ID
        and info["images_sha256"] == row["images_sha256"]
        and (backbone_sha256 is None or info["backbone_sha256"] == backbone_sha256)
        and sha256(path) == info["features_sha256"],
        f"mixed or stale features: {folder}",
    )
    array = np.load(path, mmap_mode="r")
    require(array.shape == (row["length"], *FEATURE_SHAPE) and array.dtype == np.float16, "bad SigLIP features")
    return array, info


def extract(root, checkpoint, output, *, device="cuda:0", batch=32, shard=0, shards=1, expected_sha256=None):
    require(batch > 0 and 0 <= shard < shards, "invalid batch/shard")
    rows = read_json(root / "manifest.json")[shard::shards]
    digest = sha256(checkpoint)
    require(not expected_sha256 or expected_sha256 == digest, "wrong pi05_base_torch checkpoint")
    encoder = load_encoder(checkpoint, device)
    output.mkdir(exist_ok=True, parents=True)
    print("frozen", FEATURE_ID, digest, "shard", shard, "episodes", len(rows), flush=True)
    for i, row in enumerate(rows):
        name = row["name"]
        require(Path(name).name == name and name not in ("", ".", ".."), "invalid recording name")
        dest = output / name
        if dest.exists():
            load_features(output, row, digest)
            continue
        path = root / "cache" / (name + ".npy")
        require(sha256(path) == row["images_sha256"], f"camera cache changed at {name}")
        images = np.load(path, mmap_mode="r")
        require(len(images) == row["length"], "camera length mismatch")
        features = np.empty((len(images), *FEATURE_SHAPE), dtype=np.float16)
        for start in range(0, len(images), batch):
            x = torch.tensor(images[start : start + batch], device=device)
            features[start : start + batch] = encode(encoder, x).cpu().numpy()
        require(np.isfinite(features).all(), f"nonfinite SigLIP output at {name}")
        with new_directory(dest) as tmp:
            np.save(tmp / "features.npy", features)
            info = {
                "encoder": FEATURE_ID,
                "backbone_sha256": digest,
                "images_sha256": row["images_sha256"],
                "features_sha256": sha256(tmp / "features.npy"),
            }
            (tmp / "source.json").write_text(json.dumps(info, indent=2) + "\n")
        print(shard, i + 1, "/", len(rows), name, len(images), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--expected-sha256")
    extract(**vars(parser.parse_args()))
