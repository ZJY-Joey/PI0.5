"""Offline RECAP adaptation for the single-task UR10e yellow block experiment."""

import contextlib
import hashlib
import json
from pathlib import Path
import tempfile

HORIZON = 50
DEFAULT_VALUE_LIMIT = 1_800  # 60 seconds of recorded actions at 30 Hz.
PROMPT = "Insert the yellow block into the first slot of the tray."


def timeout_end(row, start):
    """Match the one complete action window containing the final timeout event."""
    return (
        start + HORIZON == row["length"]
        and (row.get("terminal_reason") or row.get("terminal")) == "timeout"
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
    for suffix, key in (("npz", "arrays_sha256"), ("npy", "images_sha256")):
        path = cache / f"{row['name']}.{suffix}"
        require(sha256(path) == row[key], f"rollout changed: {path.name}")
