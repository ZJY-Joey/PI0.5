"""MYK only. One exclusive four-PPU DAgger training job, bounded at the V4 schedule end."""

import csv
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

from cadence import PAUSED
from cadence import STEPS
from cadence import after
from pools import aggregate
from pools import index
from quota import audit
from quota import plan_for
from quota import tally
from shared import CKPTS
from shared import M4
from shared import MIN_CORRECTIONS
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import split_cases
from shared import validate_checkpoint
from shared import write

LOG = RUN / "logs"
LOOP = RUN / "loop"


def status(step, phase, **items):
    row = dict(step=step, phase=phase, unix=time.time(), pid=os.getpid(), **items)
    write(RUN / "status.json", row)
    with (RUN / "history.jsonl").open("a") as f:
        f.write(json.dumps(row) + "\n")
    print("CONTROLLER", row, flush=True)


def run(cmd, log):
    with (LOG / log).open("a") as f:
        print(time.strftime("%FT%T"), cmd, file=f, flush=True)
        subprocess.run([str(c) for c in cmd], check=True, stdout=f, stderr=subprocess.STDOUT, cwd=RUN / "sim")


def free_cards():
    require(os.environ["CUDA_VISIBLE_DEVICES"] == "4,5,6,7", "wrong PPU group")
    for _ in range(16):
        vals = subprocess.check_output(
            ["/usr/local/cuda/bin/nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        used = {int(i): int(k) for i, k in csv.reader(vals.splitlines())}
        if all(used[g] < 500 for g in (4, 5, 6, 7)):
            return
        time.sleep(4)
    raise RuntimeError("PPU 4-7 not released; no process was stopped")


def metrics(step):
    if step == PAUSED:
        # Manual save before validation. Preserve closed-loop results without inventing offline losses.
        return dict(
            step=step,
            sim_rtc=None,
            real_rtc=None,
            sim_mm=None,
            real_mm=None,
            **read(ROOT / str(step) / "recap/V.json")["counts"],
        )
    path = (M4.parent if step == 4000 else CKPTS) / "validation.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines() if json.loads(x)["step"] == step]
    require(rows, "no offline validation")
    row = rows[-1]
    return dict(
        step=step,
        sim_rtc=row["sim_val_loss_rtc"],
        real_rtc=row["val_loss_rtc"],
        sim_mm=row["sim_val_pos_rmse_rtc_mm"],
        real_mm=row["val_pos_rmse_rtc_mm"],
        **read(ROOT / str(step) / "recap/V.json")["counts"],
    )


def extend(curve):
    # This criterion is fixed before observing the new models. Never inspect H or D for model selection.
    a, b, c = [row for row in curve if row["step"] in (5000, 6000, 7000)]
    require([i["step"] for i in (a, b, c)] == [5000, 6000, 7000], "invalid curve")
    guard = (
        c["abort"] == 0
        and c["success"] >= b["success"]
        and c["lifted"] >= b["lifted"]
        and c["real_rtc"] <= 1.03 * b["real_rtc"]
    )
    falling = c["sim_rtc"] < b["sim_rtc"] and c["sim_rtc"] <= 0.99 * a["sim_rtc"]
    better = c["success"] >= b["success"] + 2 and c["sim_rtc"] <= 1.02 * b["sim_rtc"]
    return {
        "extend": guard and (falling or better),
        "guard": guard,
        "sim_loss_improving": falling,
        "closed_loop_improving": better,
        "budget_cap": 8000,
        "compared": [a, b, c],
    }


def collect_until_ready(step):
    root = ROOT / str(step)
    validate_checkpoint(step)
    plan = plan_for(step)
    while True:
        require(shutil.disk_usage(RUN).free > 50 * 2**30, "low disk space")
        wave = plan["wave"]
        status(step, "preparing_scenes", plan=plan)
        run([sys.executable, LOOP / "scenes.py", plan["first"], plan["last"]], f"{step}.scenes.log")
        pending = "".join(
            group
            for group in "VD"
            if any(
                not (root / "recap" / group / f"{group}{i:03d}" / "verification.json").is_file()
                for i, _ in split_cases(step, group)
            )
        )
        if pending:
            status(step, "autonomous_and_expert", groups=pending, plan=plan)
            free_cards()
            run(["bash", LOOP / "wave.sh", step, pending, wave], f"{step}.wave.log")
        if any(
            not (root / "expert" / f"D{i:03d}" / "branch.json").is_file()
            or (step >= PAUSED and not (root / "recoveries" / f"D{i:03d}" / "index.json").is_file())
            for i, _ in split_cases(step, "D")
        ):
            run([sys.executable, LOOP / "branch.py", step], f"{step}.remaining.log")
        status(step, "verify_and_aggregate", wave=wave)
        summary = audit(step, tally(step))
        write(root / f"progress-{wave:02d}.json", summary)
        if summary["ready"]:
            result = aggregate(step)
            require(result["accepted"] >= MIN_CORRECTIONS, "insufficient verified expert episodes")
            write(root / "DV.done", summary)
            return result
        status(step, "supplement", **{k: v for k, v in summary.items() if k != "step"})
        plan = dict(plan, last=plan["last"] + summary["additional_attempts"], wave=wave + 1)
        write(root / "plan.json", plan)


def main():
    require((RUN / "logs/input_check.log").read_text().find("AdamW OK 670") >= 0, "preflight missing")
    curve = []
    for step in STEPS:
        root = ROOT / str(step)
        require(shutil.disk_usage(RUN).free > 50 * 2**30, "low disk space")
        require((checkpoint(step) / "optimizer.pt").is_file(), "missing optimizer")
        if (root / "DV.done").exists():
            # A resumed segment reuses its sealed data, including the original 107 corrections.
            validate_checkpoint(step)
            info = read(root / "pool/info.json")
            require(read(root / "quota.json")["ready"] and info["accepted"] >= MIN_CORRECTIONS, "unsealed pool")
        else:
            info = collect_until_ready(step)
        curve.append(metrics(step))
        write(RUN / "curve.json", curve)
        status(step, "verified", curve=curve[-1], pool=info)
        if step == 7000:
            decision = extend(curve)
            write(RUN / "extension.json", decision)
            if not decision["extend"]:
                break
        if step == 8000:
            break
        if checkpoint(after(step)).exists():
            require(
                read(checkpoint(after(step)) / "sources.json")["corrections"] == read(root / "chain.json"),
                "old checkpoint lineage mismatch",
            )
            continue
        start = step
        free_cards()
        status(
            start,
            "training",
            pool_step=step,
            target=after(step),
            devices=[4, 5, 6, 7],
            new_episodes=info["accepted"],
            total_corrections=read(root / "quota.json")["total"],
        )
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
            f"train-{start}-{after(step)}.log",
        )
        require((checkpoint(after(step)) / "optimizer.pt").exists(), "training ended before checkpoint")
    status(step, "held_out")
    if not (ROOT / str(step) / "H.wave-done").exists():
        free_cards()
        run(["bash", LOOP / "wave.sh", step, "H"], f"{step}.held_out.log")
    index(step, "H")
    status(
        step, "completed", checkpoint=str(checkpoint(step)), held_out=read(ROOT / str(step) / "recap/H.json")["counts"]
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        traceback.print_exc()
        last = read(RUN / "status.json") if (RUN / "status.json").exists() else {}
        status(last.get("step", 4000), "failed", error=str(e), during=last.get("phase"))
        raise
