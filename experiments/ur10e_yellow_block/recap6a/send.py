"""Transmit only published policy exports. All hashes refer to uncompressed file bytes."""

import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
import time

BLOCK = 16 << 20
PACK = struct.Struct("<4I32s")
M = "model.safetensors"
BASE = "122789d280d8ca83899ff48ce684eac672e42740afb4efd6048e5e297fc2ea55"
ALGO = "ur10e_recap5_positive_cfg_v1"
STEPS = (500, 1000, 2000)


def header(file):
    with file.open("rb") as f:
        raw = f.read(8)
        n = int.from_bytes(raw, "little")
        assert 0 < n <= 16_000_000
        h = f.read(n)
        spec = json.loads(h)
        meta = spec.pop("__metadata__", {})
        assert len(spec) == 1282
        assert max(t["data_offsets"][1] for t in spec.values()) + n + 8 == file.stat().st_size
        return raw + h, spec, meta


def encode(a, b, width):
    import numpy as np
    import zstandard as zs

    if a == b:
        return 0, b""
    typ = "<u" + str(width)
    diff = np.frombuffer(b, typ) - np.frombuffer(a, typ)
    packed = zs.ZstdCompressor(level=2, write_checksum=True).compress(diff.view("u1").reshape(-1, width).T.tobytes())
    return width, packed


def decode(a, width, payload):
    import numpy as np
    import zstandard as zs

    if width == 0:
        assert not payload
        return a
    assert width in (2, 4)
    data = zs.ZstdDecompressor().decompress(payload, max_output_size=len(a))
    assert len(data) == len(a)
    diff = np.frombuffer(data, "u1").reshape(width, -1).T.copy().reshape(-1)
    typ = "<u" + str(width)
    return (diff.view(typ) + np.frombuffer(a, typ)).tobytes()


def main():
    root = Path(os.environ["ROOT"])
    assert __debug__ and Path.cwd() == root == Path("/home/dekc/outputs/recap6a-20261230")
    mode = sys.argv[1]
    n = int(sys.argv[2])
    assert n in STEPS
    directory = root / "policy" / str(n)
    if mode == "wait":
        for _ in range(100):
            if (directory / "SHA256SUMS").is_file():
                break
            if (root / "train.rc").exists():
                print(json.dumps(dict(state="stopped")))
                return
            time.sleep(3)
        else:
            print(json.dumps(dict(state="waiting")))
            return
    model = directory / M
    parent = (Path(os.environ["PARENT"]) if n == 500 else directory.parent / "500") / M
    assert model.resolve(strict=True) == model and parent.resolve(strict=True) == parent
    r = json.loads((directory / "receipt.json").read_text())
    assert r["step"] == n and r["algorithm"] == ALGO and r["strict_reload"] and r["parent"]["sha256"] == BASE
    assert model.stat().st_size == r["size"]
    parent_hash = BASE if n == 500 else json.loads((parent.parent / "receipt.json").read_text())["sha256"]
    h0, spec0, _ = header(parent)
    h1, spec1, meta = header(model)
    assert spec0 == spec1 and meta["openpi_policy"] == ALGO
    if mode == "wait":
        keys = [r["norm_path"], "metadata.pt", "config.json", "receipt.json", "SHA256SUMS"]
        files = {k: (directory / k).read_bytes() for k in keys}
        hashes = {k: v for v, k in (line.split() for line in files["SHA256SUMS"].decode().splitlines())}
        assert hashes == {
            **{k: hashlib.sha256(v).hexdigest() for k, v in files.items() if k != "SHA256SUMS"},
            M: r["sha256"],
        }
        print(
            json.dumps(
                dict(
                    state="ready",
                    config_bytes=(directory / "config.json").stat().st_size,
                    head=base64.b64encode(h1).decode(),
                    reference=parent_hash,
                    files={k: base64.b64encode(v).decode() for k, v in files.items()},
                )
            )
        )
        return
    assert mode == "blocks" and sys.argv[3] == r["sha256"]
    stream = sys.stdout.buffer
    with parent.open("rb") as old, model.open("rb") as new:
        for arg in sys.argv[4:]:
            i = int(arg)
            offset = i * BLOCK
            assert 0 <= offset < model.stat().st_size - len(h1)
            old.seek(len(h0) + offset)
            new.seek(len(h1) + offset)
            a, b = old.read(BLOCK), new.read(BLOCK)
            assert len(a) == len(b) > 0
            size = 4 if offset < (544 << 20) else 2
            width, block = encode(a, b, size)
            stream.write(PACK.pack(i, len(b), width, len(block), hashlib.sha256(b).digest()))
            stream.write(block)
            stream.flush()


if __name__ == "__main__":
    main()
