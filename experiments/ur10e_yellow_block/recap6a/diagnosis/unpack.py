from pathlib import Path as P
import os, sys, hashlib, json
from send import M, header, BLOCK, PACK, decode, BASE

f = P(os.environ["ROOT"]) / "diagnosis/clean-2000"
assert f.resolve() == f and f.parent.parent == P.cwd()
ref = P(os.environ["PARENT"]) / M
dst = f / M
part = f / "model.part"
assert not dst.exists() and not dst.is_symlink()
rec = json.loads((f / "receipt.json").read_text())
assert rec["sha256"] == "ff134b61513a41cf11522635044acd95e88a62cc264d44dc0bb1711ae3afd2f1"
head, spec, _ = header(ref)
with (f / "delta.bin").open("rb") as data, ref.open("rb") as old, part.open("xb") as out:
    assert old.read(len(head)) == head
    b = data.read(8)
    n = int.from_bytes(b, "little")
    assert 0 < n < 1 << 24
    new = data.read(n)
    s = json.loads(new)
    assert s.pop("__metadata__")["openpi_policy"] == rec["algorithm"] and spec == s
    out.write(b + new)
    h = hashlib.sha256(b + new)
    for i in range((ref.stat().st_size - len(head) + BLOCK - 1) // BLOCK):
        j, k, w, m, check = PACK.unpack(data.read(PACK.size))
        assert i == j and 0 < k <= BLOCK and 0 <= m <= 2 * BLOCK
        block = decode(old.read(k), w, data.read(m))
        assert hashlib.sha256(block).digest() == check
        h.update(block)
        out.write(block)
    assert old.read(1) == data.read(1) == b""
    out.flush()
    os.fsync(out.fileno())
assert h.hexdigest() == rec["sha256"]
part.rename(dst)
print(h.hexdigest(), dst)
