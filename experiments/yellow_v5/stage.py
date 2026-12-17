"""Assemble the code for a V5 experiment outside the checkout. Never launch a job."""

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# DAgger restored AdamW from a V4 seed. The later RECAP trainer requires a V5 parent.
DAGGER_BASE = "67c9c690cac9e2f56af2fdc8606ebdc0041750a0"
TRAINER_HASHES = {
    "scripts/train_pytorch.py": "d82ee687486ef1f9b5af86f121031d8e8950cf4f6449fc77f9c6001eb440a83d",
    "src/openpi/training/recap/policy.py": "a6472a3420266a619df5402489394263625164760a2f918d9a6a73fa03a3ff6e",
}
CODE = ("src", "scripts", "packages/openpi-client/src", "examples/__init__.py", "examples/ur10e_recap")
SIM = ("examples/ur10e_slot", "examples/ur10e_yellow_v4")


def archive(revision, target, *, simulation=False):
    """Export tracked Python files, plus the existing robot description for the simulator."""
    paths = (*CODE, *SIM) if simulation else CODE
    git = ["git", "-C", str(ROOT)]
    inventory = subprocess.check_output([*git, "ls-tree", "-r", "--name-only", revision, "--", *paths], text=True)
    selected = [
        p
        for p in inventory.splitlines()
        if p.endswith(".py")
        or p == "examples/ur10e_yellow_v4/cal.json"
        or (p.startswith("examples/ur10e_slot/") and p.endswith((".xml", ".obj", ".stl", "/LICENSE")))
    ]
    target.mkdir()
    data = subprocess.check_output([*git, "archive", revision, "--", *selected])
    subprocess.run(["tar", "-xf", "-"], input=data, cwd=target, check=True)


def copy_scripts(source, target):
    target.mkdir(exist_ok=True)
    for path in (HERE / source).iterdir():
        if path.suffix in {".sh", ".py"} and path.is_file() and not path.is_symlink():
            shutil.copy2(path, target / path.name)


def apply(target, name):
    subprocess.run(["git", "apply", str(HERE / "patches" / name)], check=True, cwd=target)


def stage(run, variant):
    if run.is_relative_to(ROOT) or run.exists():
        raise ValueError("Choose a new run directory outside this checkout")
    if (
        subprocess.run(["git", "rev-parse", "--git-dir"], cwd=run.parent, capture_output=True, check=False).returncode
        == 0
    ):
        raise ValueError("The run directory must be outside any Git worktree")
    run.mkdir(mode=0o700)
    repo = run / "repo"
    archive(DAGGER_BASE, repo, simulation=True)
    apply(repo, "trainer.patch")
    apply(repo, "registered.patch")
    for path, expected in TRAINER_HASHES.items():
        if hashlib.sha256((repo / path).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected DAgger trainer in {path}")

    for name in ("loop", "sim", "through_8000"):
        copy_scripts(name, run / name)
    shutil.copy2(repo / "examples/ur10e_yellow_v4/cal.json", run / "sim/cal.json")
    if variant == "mix3k":
        apply(run, "mix3k.patch")
        (run / "loop").rename(run / "dagger_loop")
        (run / "sim").rename(run / "dagger_sim")
        (run / "through_8000").rename(run / "dagger_pipeline")
        copy_scripts("mix3k", run / "dagger_loop")
    else:
        copy_scripts("mix4k", run / "loop")
        for name in ("recap_rounds_v2", "recap_value_v2", "recap_fit_v2", "paired100"):
            copy_scripts(name, run / name)
        extra = run / "paired100/extra_8000"
        copy_scripts("paired100/extra_8000", extra)
        for filename in ("worker.py", "audit.py", "run.sh", "verify_all.sh"):
            shutil.copy2(extra.parent / filename, extra / filename)
        for template in ("paired100/results.html", "recap_value_v2/view.html"):
            shutil.copy2(HERE / template, run / template)
        archive("HEAD", run / "recap_rounds_v2/code")
    print(f"Staged {variant} code in {run}. External inputs and preflight checks are still required.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=("mix3k", "mix4k"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    stage(args.destination.resolve(), args.variant)
