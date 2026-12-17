"""Wait for the active 8k job to finish. Collect, label, train and validate exactly twice."""

from datetime import UTC
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from cadence import STEPS
from replay_data import assemble
from replay_data import audit_labels
from replay_data import historical
from replay_data import make_cache
from replay_data import select
from rollouts import BASE
from rollouts import CARDS
from rollouts import POLICY
from rollouts import gather
from rollouts import protected_json
from shared import CFG
from shared import N_V
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import digest
from shared import read
from shared import require
from shared import write

LOGS = BASE / "logs"
PYTHON = sys.executable
PROOF = "assets/yellow_v5/train/norm_stats.json"


def state(phase, **details):
    row = {"phase": phase, "pid": os.getpid(), "utc": datetime.now(UTC).isoformat(timespec="seconds"), **details}
    write(BASE / "status.json", row)
    if not phase.startswith("waiting"):
        with (BASE / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        print(row, flush=True)


def boundary():
    if (BASE / "STOP").is_file():
        state("stopped")
        raise SystemExit(0)


def finished(data):
    return data.get("phase") == "completed" and data.get("step") == 8000 and data.get("collection_done") is True


def wait_for_dagger(lock):
    while True:
        boundary()
        data = read(RUN / "status.json")
        if finished(data):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                state("waiting_dagger_unlock")
            else:
                require(
                    finished(read(RUN / "status.json")) and (ROOT / "8000/DV.done").is_file(), "final D/V not ready"
                )
                return
        else:
            state("waiting_dagger", dagger_step=data["step"], dagger_phase=data["phase"], target=data.get("target"))
        time.sleep(30)


def idle():
    while True:
        boundary()
        values = subprocess.check_output(
            ["/usr/local/cuda/bin/nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        used = dict(tuple(map(int, r.split(","))) for r in values.strip().splitlines())
        if all(used[i] < 500 for i in CARDS):
            return
        state("waiting_devices", used_mib={str(i): used[i] for i in CARDS})
        time.sleep(20)


def command(name, args, devices="", **settings):
    boundary()
    with (LOGS / f"{name}.log").open("a") as stream:
        print(datetime.now(UTC).isoformat(), args, file=stream, flush=True)
        return subprocess.run(
            [PYTHON, "-B", "-u", *map(str, args)],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=devices, **settings),
            cwd=RUN / "sim",
            stdout=stream,
            stderr=subprocess.STDOUT,
            check=False,
        ).returncode


def selected_dagger(steps=STEPS):
    candidates = {s: historical(s, "V") for s in steps if s > 4000}
    result = select(candidates, candidates[steps[-1]])
    step = result["selected"]
    ckpt = checkpoint(step)
    proof = read(ROOT / str(step) / "checkpoint.json")
    require(proof["source"] == str(ckpt) and read(ckpt / "sources.json")["end_step"] == step, "checkpoint mismatch")
    for filename in ("sources.json", "model.safetensors", PROOF):
        require(digest(ckpt / filename) == proof["sha256"][filename], "DAgger artifact mismatch")
    result["source"] = {
        "id": f"dagger_{step}",
        "step": step,
        "path": str(ckpt),
        "config": CFG,
        "sha256": proof["sha256"]["model.safetensors"],
    }
    return result


def value_round(folder, root):
    labels = folder / "labels"
    if not labels.is_dir():
        idle()
        state("value", stage=folder.name, device=5, epochs=8, batch=128)
        args = [
            "-m",
            "openpi.training.recap.value",
            root,
            labels,
            "--device",
            "cuda",
            "--epochs",
            "8",
            "--batch",
            "128",
            "--limit",
            "900",
            "--quantile",
            "0.6",
            "--seed",
            "42",
        ]
        for attempt in range(2):
            if command(f"{folder.name}-value", args, "5") == 0:
                break
            if not attempt:
                idle()
        require(labels.is_dir(), "value training failed, see value log")
    state("checking_labels", stage=folder.name)
    result = audit_labels(root, labels)
    state("labels_ready", stage=folder.name, **result)
    return labels


def policy_round(folder, root, labels, parent):
    directory = folder / "checkpoints" / POLICY / "policy"
    if not (directory / "1000").is_dir():
        args = [
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nnodes=1",
            "--nproc_per_node=4",
            BASE / "train_round.py",
            folder,
        ]
        for attempt in range(3):
            idle()
            resume = (directory / "500").is_dir()
            if directory.exists() and not resume:
                # Never discard or overwrite an interrupted first segment.
                directory.rename(directory.with_name(f"interrupted-{time.time_ns()}"))
            state("policy", stage=folder.name, steps=1000, devices=list(CARDS), resume=resume, attempt=attempt + 1)
            rc = command(
                f"{folder.name}-policy",
                args,
                "4,5,6,7",
                RECAP_REAL=str(root),
                RECAP_LABELS=str(labels),
                CONTINUE_RECAP="1" if resume else "0",
            )
            if (directory / "1000").is_dir():
                if rc:
                    state("post_save_warning", stage=folder.name, return_code=rc)
                break
        require((directory / "1000").is_dir(), "training did not reach 1000")
    data = read(folder / "data.json")
    proof = read(directory / "sources.json")
    require(
        proof["source_draws"] == data["policy_draws"]
        and proof["parent_sha256"] == parent["sha256"]
        and proof["value_report_sha256"] == digest(labels / "report.json")
        and proof["norm_sha256"] == digest(Path(parent["path"]) / PROOF)
        and proof["config"] == POLICY,
        "policy inputs changed",
    )
    checkpoints = {}
    for step in (500, 1000):
        ckpt = directory / str(step)
        require(
            read(ckpt / "sources.json") == proof
            and digest(ckpt / PROOF) == proof["norm_sha256"]
            and (ckpt / "optimizer.pt").stat().st_size > 0
            and (ckpt / "metadata.pt").is_file(),
            "bad RECAP output",
        )
        checkpoints[step] = {
            "id": f"{folder.name}_{step}",
            "step": step,
            "config": POLICY,
            "path": str(ckpt),
            "sha256": digest(ckpt / "model.safetensors"),
        }
    return checkpoints


def evaluate(folder, checkpoints, reference):
    evaluations = {}
    for step, source in checkpoints.items():
        idle()
        state("validation", stage=folder.name, step=step)
        evaluations[step] = gather(f"{folder.name}-V-{step}", source, "V", 1, N_V)
    result = select(evaluations, reference)
    chosen = result["selected"]
    result["source"] = checkpoints[chosen]
    protected_json(folder / "selection.json", result)
    return result["source"], evaluations[chosen]


def execute():
    require(shutil.disk_usage(BASE).free > 260 << 30, "insufficient storage for new rollouts and weights")
    state("select_dagger")
    choice = selected_dagger()
    protected_json(BASE / "dagger.json", choice)
    parent = choice["source"]
    require(command("dagger-preflight", ["-m", "openpi.training.recap.preflight", parent["path"]]) == 0, "bad parent")
    reference = historical(parent["step"], "V")
    extra = recap = validation = None
    chosen = parent
    previous = None
    for stage, count, first in (("round1", 500, 50001), ("round2", 300, 70001)):
        folder = BASE / stage
        folder.mkdir(exist_ok=True)
        idle()
        state("collect", stage=stage, requested=count, source=chosen["id"])
        fresh = gather(f"{stage}-D", chosen, "D", first, count)
        if stage == "round1":
            extra = fresh
        else:
            recap = fresh
        boundary()
        state("cache", stage=stage, added=len(fresh), success=sum(r["success"] for r in fresh))
        rows = assemble(parent["sha256"], extra, recap, validation)
        root = make_cache(folder, rows, previous)
        labels = value_round(folder, root)
        checkpoints = policy_round(folder, root, labels, parent)
        chosen, validation = evaluate(folder, checkpoints, reference)
        previous = root
        state("round_ready", stage=stage, selected=chosen["id"], **read(folder / "data.json"))
    result = {name: read(BASE / name / "selection.json") for name in ("round1", "round2")}
    protected_json(BASE / "results.json", {"dagger": choice, **result})
    state("completed", final=chosen["path"], results=str(BASE / "results.json"))


def main():
    require(
        BASE == RUN / "recap_rounds_v2"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and Path(os.environ["JOB"]) == BASE
        and __debug__,
        "wrong controller environment",
    )
    LOGS.mkdir(exist_ok=True)
    with (BASE / "job.lock").open("a") as lock, (RUN / "job.lock").open("a") as owner:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (BASE / "results.json").is_file():
            return
        try:
            wait_for_dagger(owner)
            execute()
        except Exception as error:
            traceback.print_exc()
            state("failed", error=str(error))
            raise


if __name__ == "__main__":
    main()
