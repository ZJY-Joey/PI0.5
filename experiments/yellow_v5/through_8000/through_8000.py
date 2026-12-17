"""Resume the single MYK job through 8k, including the final validation and held-out evaluation."""

import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from cadence import STEPS
from cadence import before
import collect_only
from controller import LOOP
from controller import free_cards
from controller import index
from controller import run
from controller import status
from shared import MIN_CORRECTIONS
from shared import N_H
from shared import N_V
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import write
import train_segment

HERE = Path(__file__).resolve().parent
TARGETS = tuple(range(5500, 8001, 500))
FINAL = TARGETS[-1]


def verify(script, step):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", LP_NUM_THREADS="1")
    with (RUN / "logs" / f"{step}.{script.stem}.log").open("a") as log:
        subprocess.run(
            [sys.executable, "-B", "-u", str(script), str(step)],
            check=True,
            cwd=RUN / "sim",
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )


def confirm_pool(step):
    report = read(RUN / "reports" / f"verified-inputs-{step}.json")
    root = ROOT / str(step)
    quota = read(root / "quota.json")
    require(
        (root / "DV.done").is_file()
        and quota["ready"]
        and quota["accepted"] == report["new_scenes"] >= MIN_CORRECTIONS
        and quota["total"] == report["all_scenes"]
        and report["autonomous_V"] == N_V
        and report["source_sha256"] == read(root / "checkpoint.json")["sha256"]["model.safetensors"],
        "missing or inconsistent collection",
    )
    return report


def main():
    subprocess.run(["sha256sum", "--quiet", "-c", "active.sha256"], check=True, cwd=RUN)
    subprocess.run(["sha256sum", "--quiet", "-c", "pipeline.sha256"], check=True, cwd=HERE)
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6,7", "wrong devices")
    require(STEPS[STEPS.index(5000) + 1 :] == TARGETS and FINAL == 8000, "unexpected schedule")
    require(
        not any((ROOT / str(s) / "recap/H.json").exists() for s in STEPS if s < FINAL), "H already evaluated earlier"
    )
    require(collect_only.__file__ == str(HERE / "collect_only.py"), "wrong collection entry point")
    require(checkpoint(5500).is_dir(), "first handoff must follow the 5500 save")
    for target in TARGETS:
        start = before(target)
        inputs = confirm_pool(start)
        if not checkpoint(target).exists():
            print("CONTINUE", start, target, inputs["all_scenes"], inputs["all_expert_branches"], flush=True)
            train_segment.main(start, target)
        require(
            read(checkpoint(target) / "sources.json")["corrections"] == read(ROOT / str(start) / "chain.json"),
            "unexpected data history",
        )
        if not (RUN / "reports" / f"verified-checkpoint-{target}.json").exists():
            verify(HERE / "verify_segment.py", target)
        saved = read(RUN / "reports" / f"verified-checkpoint-{target}.json")
        require(
            saved["global_step"] == target
            and saved["actual_updates"] == 500
            and saved["trained_scenes"] == inputs["all_scenes"]
            and saved["model_and_moments_finite"],
            "checkpoint verification failed",
        )
        if not (ROOT / str(target) / "DV.done").exists():
            collect_only.main(target)
        if not (RUN / "reports" / f"verified-inputs-{target}.json").exists():
            verify(HERE / "verify_round.py", target)
        confirm_pool(target)
    require(confirm_pool(FINAL)["next_step"] is None, "unexpected next target")
    status(FINAL, "held_out", checkpoint=str(checkpoint(FINAL)))
    root = ROOT / str(FINAL)
    if not (root / "H.wave-done").exists():
        free_cards()
        run(["bash", LOOP / "wave.sh", FINAL, "H"], f"{FINAL}.held_out.log")
    held = index(FINAL, "H")
    require(len(held) == N_H and all(r["split"] == "test" for r in held), "held-out set incomplete")
    report = confirm_pool(FINAL)
    status(
        FINAL,
        "completed",
        checkpoint=str(checkpoint(FINAL)),
        collection_done=True,
        devices=[4, 5, 6, 7],
        validation=read(RUN / "curve.json")[-1],
        held_out=read(root / "recap/H.json")["counts"],
        trained_corrections=report["prior_trained_scenes"],
        total_corrections=report["all_scenes"],
        new_episodes=report["new_scenes"],
        stop_step=FINAL,
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        traceback.print_exc()
        write(HERE / "interrupted.json", {"unix": time.time(), "error": str(exc), "state": read(RUN / "status.json")})
        raise
