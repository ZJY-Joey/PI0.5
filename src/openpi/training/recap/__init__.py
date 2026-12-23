"""Offline RECAP adaptation for the single-task UR10e yellow block experiment."""

import contextlib
import hashlib
import json
from pathlib import Path
import re
import tempfile

HORIZON = 50
PROMPT = "Insert the yellow block into the first slot of the tray."
CONFIG = "pi05_ur10e_yellow_real_recap"
ASSET = "yellow_real_recap/train"
REAL_PARENT = re.compile(
    r"pi05_ur10e_yellow_block_slot1_(?:rtc_(?:52_12_12|full76)_)?(?:action_expert|vlm_lora(?:_from_base)?)"
)


def real_policy(name):
    return isinstance(name, str) and (name == CONFIG or REAL_PARENT.fullmatch(name) is not None)


def timeout_end(row, start):
    """Match the one complete action window containing the final timeout event."""
    return (
        start + HORIZON == row["length"]
        and (
            row["terminal_reason"] == "timeout"
            or (row["terminal_reason"] == "completed" and row["length"] == row["limit"])
        )
        and not row["success"]
        and not row.get("assisted", False)
    )


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextlib.contextmanager
def new_directory(output):
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp)
        yield path
        path.rename(output)


def verify_rollout(cache, row):
    """Labels only apply to the images, states, ownership and actions used to compute them."""
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", row["name"]), "invalid trial ID")
    for suffix, key in (("npz", "arrays_sha256"), ("npy", "images_sha256")):
        path = cache / f"{row['name']}.{suffix}"
        require(sha256(path) == row[key], f"rollout changed: {path.name}")
