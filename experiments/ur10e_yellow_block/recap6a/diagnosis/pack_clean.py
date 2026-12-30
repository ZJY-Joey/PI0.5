from pathlib import Path as P
import sys, hashlib, json, time
from send import M, header, BLOCK, PACK, encode, BASE

source = P(sys.argv[1])
ref = P("local-parent") / M
s = source / M
a, sp, _ = header(ref)
b, tp, _ = header(s)
assert tp == sp
j = json.loads((source / "receipt.json").read_text())
assert j["sha256"] == "ff134b61513a41cf11522635044acd95e88a62cc264d44dc0bb1711ae3afd2f1"
assert j["parent"]["sha256"] == BASE and j["step"] == 2000
h = hashlib.sha256(b)
k = hashlib.sha256(a)
out = P("diagnosis/clean-2000/delta.bin")
with ref.open("rb") as x, s.open("rb") as y, out.with_suffix(".part").open("xb") as w:
    x.seek(len(a))
    y.seek(len(b))
    w.write(b)
    for i in range((s.stat().st_size - len(b) + BLOCK - 1) // BLOCK):
        f = x.read(BLOCK)
        g = y.read(BLOCK)
        assert len(f) == len(g) > 0
        h.update(g)
        k.update(f)
        width, data = encode(f, g, 4 if i * BLOCK < (544 << 20) else 2)
        w.write(PACK.pack(i, len(g), width, len(data), hashlib.sha256(g).digest()))
        w.write(data)
        if i % 60 == 0:
            print(time.strftime("%H:%M:%S"), i, w.tell(), flush=True)
assert h.hexdigest() == j["sha256"] and k.hexdigest() == BASE
out.with_suffix(".part").rename(out)
print("reference verified", h.hexdigest(), out.stat().st_size)
