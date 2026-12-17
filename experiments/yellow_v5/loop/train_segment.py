"""Run exactly one authorized training segment, save and stop before any further update."""

import json
import shutil
import sys
import traceback

from cadence import STARTS
from cadence import after
from controller import LOOP
from controller import free_cards
from controller import run
from controller import status
from correction_windows import specification
from shared import CKPTS
from shared import MIN_CORRECTIONS
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import validate_checkpoint


def main(start, target):
    require(start in STARTS and target == after(start), "not a single scheduled segment")
    current = read(RUN / "status.json")
    require(current["phase"] in ("paused", "segment_interrupted") and current["step"] == start, "wrong paused step")
    root = ROOT / str(start)
    quota = read(root / "quota.json")
    chain = read(root / "chain.json")
    require(
        (root / "DV.done").is_file() and quota["ready"] and quota["accepted"] >= MIN_CORRECTIONS,
        "unsealed training pool",
    )
    require(
        chain[-1] == read(root / "pool/info.json") and sum(r["accepted"] for r in chain) == quota["total"],
        "quota changed",
    )
    require(shutil.disk_usage(RUN).free > 50 * 2**30, "low disk")
    require(not checkpoint(target).exists() and not (CKPTS / f"tmp_{target}").exists(), "output already exists")
    proof = validate_checkpoint(start)
    free_cards()
    status(
        start,
        "training",
        target=target,
        pool_step=start,
        devices=[4, 5, 6, 7],
        new_episodes=quota["accepted"],
        total_corrections=quota["total"],
        stop_after_checkpoint=True,
    )
    try:
        run(
            [
                sys.executable,
                "-u",
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nnodes=1",
                "--nproc_per_node=4",
                LOOP / "train.py",
                start,
            ],
            f"train-{start}-{target}.log",
        )
        require((checkpoint(target) / "optimizer.pt").is_file(), "no optimizer saved")
        status(target, "verifying_checkpoint", start_step=start)
        sources = read(checkpoint(target) / "sources.json")
        require(
            sources["start_step"] == start
            and sources["end_step"] == target
            and sources["corrections"] == chain
            and sources["window_sampler"] == specification()
            and sources["parent_sha256"] == proof["sha256"]["model.safetensors"]
            and sources["optimizer_sha256"] == proof["sha256"]["optimizer.pt"],
            "wrong training lineage",
        )
        validate_checkpoint(target)
        rows = [json.loads(line) for line in (CKPTS / "validation.jsonl").read_text().splitlines()]
        validation = next(r for r in reversed(rows) if r["step"] == target)
        status(
            target,
            "paused",
            start_step=start,
            actual_updates=target - start,
            checkpoint=str(checkpoint(target)),
            trained_corrections=quota["total"],
            total_corrections=quota["total"],
            collection_done=False,
            offline_validation=validation,
        )
    except Exception as exc:
        traceback.print_exc()
        status(start, "segment_interrupted", target=target, error=str(exc))
        raise


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
