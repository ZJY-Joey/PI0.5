"""Lightweight checks for the UR10e real RECAP policy. No torch, robot or pickle imports."""

import json
import math
from pathlib import Path

from openpi.training.recap import read_json
from openpi.training.recap import real as recap
from openpi.training.recap import sha256


def _model_header(path: Path, rank: int) -> None:
    with path.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if not 0 < size <= 16_000_000:
            raise ValueError(f"Invalid safetensors header in {path}")
        fields = json.loads(f.read(size))
    fields.pop("__metadata__", None)
    end = max(t["data_offsets"][1] for t in fields.values())
    if not end or path.stat().st_size != 8 + size + end:
        raise ValueError(f"Incomplete model.safetensors in {path.parent}")
    if fields["action_out_proj.weight"]["shape"][0] != 32 or fields["action_in_proj.weight"]["shape"][1] != 32:
        raise ValueError("Expected pi0.5 action projections")
    up = {k.removesuffix(".up.weight") for k in fields if k.endswith(".up.weight")}
    down = {k.removesuffix(".down.weight") for k in fields if k.endswith(".down.weight")}
    if (
        not up
        or up != down
        or any(
            fields[f"{k}.up.weight"]["shape"][1] != rank or fields[f"{k}.down.weight"]["shape"][0] != rank for k in up
        )
    ):
        raise ValueError(f"Missing or incompatible rank-{rank} LoRA pairs")


def check(path: Path) -> None:
    """Reject incomplete, misidentified or incompatible checkpoints before opening a robot session."""
    path = Path(path).expanduser().resolve(strict=True)
    if any(part.endswith(".partial") for part in path.parts) or path.name.startswith("tmp_"):
        raise ValueError("Checkpoint is still being written")
    source = read_json(path / "sources.json")
    if source["config"] != recap.CONFIG:
        raise ValueError(f"Expected {recap.CONFIG}, got checkpoint {source['config']}")
    if source["rtc_max_delay"] != 15:
        raise ValueError("Real RECAP needs RTC v2 with training max delay 15")
    if source["lora"]["rank"] != 16 or source["lora"]["alpha"] != 32:
        raise ValueError("Incompatible RECAP LoRA rank or alpha")
    norm = path / "assets" / recap.ASSET / "norm_stats.json"
    if sha256(norm) != source["norm_sha256"]:
        raise ValueError("RECAP normalization does not match sources.json")
    stats = read_json(norm)["norm_stats"]
    for key in ("state", "actions"):
        low, high = stats[key]["q01"], stats[key]["q99"]
        if (
            len(low) != 7
            or len(high) != 7
            or not all(math.isfinite(a) and math.isfinite(b) and a < b for a, b in zip(low, high, strict=True))
        ):
            raise ValueError(f"Invalid 7D {key} normalization")
    _model_header(path / "model.safetensors", source["lora"]["rank"])
