"""Non-training checks with archived D rollouts, including a D id beyond the original hundred."""

from pathlib import Path
import tempfile

from openpi.training.recap import policy
from pools import build_pool
from pools import inspect_source
from quota import next_batch
from quota import registered
from quota import require_quota
from quota import selected_branch
from shared import ROOT
from shared import RUN
from shared import model_hash
from shared import read
from shared import require
from shared import split_cases


def must_reject(callback):
    try:
        callback()
    except ValueError as exc:
        print("Rejected as expected", str(exc))
        return
    raise AssertionError("unexpected acceptance")


def check():
    first = read(RUN / "bootstrap31.json")
    require(len(first) == 31, "initial collection")
    must_reject(lambda: require_quota(4000, first))
    must_reject(lambda: require_quota(4000, [*first, first[0]]))
    must_reject(lambda: require_quota(4000, [*first, dict(first[0], case="V001")]))
    require(
        next_batch(99, 99, 140) > 0 and next_batch(100, 100, 140) == 0 and next_batch(101, 101, 140) == 0,
        "bad threshold",
    )
    registry = registered(4000)
    root = ROOT / "4000"
    for i, _epoch in split_cases(4000, "D"):
        key = f"D{i:03d}"
        report = selected_branch(root, key) / "branch.json"
        if i > 100 and report.is_file() and "row" in read(report):
            break
    else:
        raise LookupError("no post-100 verified correction yet")
    with tempfile.TemporaryDirectory(dir=RUN) as work:
        pool = Path(work) / "pool"
        info = build_pool(4000, [inspect_source(4000, "D", i, _epoch)], pool)
        sha = model_hash(4000)
        must_reject(lambda: policy.corrections(pool, sha))
        must_reject(lambda: policy.corrections(pool, sha, registered={key: "0" * 64}))
        data = policy.corrections(pool, sha, registered=registry)
        require(data.count == info["windows"] > 0, "wrong window count")
        sample = data.sample(0, data.choices[0][0][0])
        require(sample["actions"].shape == (50, 7) and sample["image"].shape == (224, 224, 3), "bad loaded sample")
        print("PASS", key, "registered windows", data.count, "model", sha[:8])
    if (root / "quota.json").exists():
        real = read(root / "pool" / "manifest.json")
        must_reject(lambda: require_quota(4000, real[:99]))
        print("At threshold", require_quota(4000, real[:100]))
        require(require_quota(4000, real) == read(root / "quota.json"), "training data changed")


if __name__ == "__main__":
    check()
