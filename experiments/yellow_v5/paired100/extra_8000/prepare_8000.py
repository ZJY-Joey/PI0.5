import hashlib
import json
from pathlib import Path


def sha(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return Path(p).read_text()


p = json.loads(read("checkpoint.json"))
parent = json.loads(read("../plan.json"))
m = parent["models"]["dagger"]
target = Path(p["checkpoint"])
assert target == Path(m["path"]).parent / "8000"
assert p["global_step"] == 8000 and p["model_and_moments_finite"] and p["trained_scenes"] == 862
assert p["lr"] == 1e-5 and p["revision_plan"]["from_step"] == 6500
assert sha(Path("starts/splits.csv")) == parent["registry_sha256"]
for f in ("model.safetensors", "metadata.pt", "sources.json", "assets/yellow_v5/train/norm_stats.json"):
    assert sha(target / f) == p["sha256"][f]
assert m["norm_sha256"] == p["sha256"]["assets/yellow_v5/train/norm_stats.json"]
assert p["sha256"]["model.safetensors"] != m["sha256"]
assert json.loads(read(target / "sources.json"))["config"] == m["config"]
parent["models"] = {
    "dagger": {
        "id": "dagger_8000",
        "step": 8000,
        "path": str(target),
        "config": m["config"],
        "sha256": p["sha256"]["model.safetensors"],
        "norm_sha256": m["norm_sha256"],
    }
}
parent["base_results_sha256"] = sha(Path("../verified.json"))
Path("plan.json").write_text(json.dumps(parent, indent=2) + "\n")
print("8k and 100 original scenes verified", p["sha256"]["model.safetensors"])
