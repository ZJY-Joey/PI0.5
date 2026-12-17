"""Overlap CPU-only expert rendering with the unmodified autonomous branch on the PPUs."""

from concurrent.futures import ProcessPoolExecutor
import sys
import time

from recovery import FIRST_STEP
from recovery import process
from shared import ROOT
from shared import require
from shared import split_cases


def replay(step):
    root = ROOT / str(step)
    waiting = {f"D{i:03d}": (step, i, epoch) for i, epoch in split_cases(step, "D")}
    deadline = time.monotonic() + 7200
    with ProcessPoolExecutor(max_workers=10 if step >= FIRST_STEP else 5) as pool:
        jobs = {}
        while waiting or jobs:
            for k in list(waiting):
                if (root / "recap" / "D" / k / "verification.json").exists():
                    jobs[k] = pool.submit(process, waiting.pop(k))
            for k in list(jobs):
                if jobs[k].done():
                    jobs.pop(k).result()
            require(time.monotonic() < deadline, f"timed out waiting for D rollouts: {list(waiting)}")
            if waiting or jobs:
                time.sleep(3)
    print("REPLAY DONE", step, flush=True)


if __name__ == "__main__":
    replay(int(sys.argv[1]))
