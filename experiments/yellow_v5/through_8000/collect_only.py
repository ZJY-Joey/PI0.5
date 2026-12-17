"""Collect only the requested revision. Do not start torchrun or evaluate H."""

import argparse
import traceback

from cadence import PAUSED
from cadence import STEPS
from cadence import after
from cadence import before
from cadence import through
from controller import collect_until_ready
from controller import metrics
from controller import status
from shared import ROOT
from shared import RUN
from shared import checkpoint
from shared import read
from shared import require
from shared import write


def main(step):
    state = read(RUN / "status.json")
    require(state["step"] == step and state["phase"] in {"paused", "collect_interrupted"}, "not at the pause")
    require(not (ROOT / str(step) / "DV.done").exists(), "collection already finished")
    next_step = after(step) if step < STEPS[-1] else None
    require(next_step is None or not checkpoint(next_step).exists(), "a newer checkpoint exists")
    src = read(checkpoint(step) / "sources.json")
    require(
        src["end_step"] == step and src["corrections"] == read(ROOT / str(before(step)) / "chain.json"),
        "source changed",
    )
    trained = sum(row["accepted"] for row in src["corrections"])
    require(trained == read(ROOT / str(before(step)) / "quota.json")["total"], "trained scene count mismatch")
    try:
        info = collect_until_ready(step)
        quota = read(ROOT / str(step) / "quota.json")
        require(quota["previous"] == trained, "historical correction count changed")
        curve = [metrics(t) for t in through(step)]
        write(RUN / "curve.json", curve)
        status(
            step,
            "paused",
            checkpoint=str(checkpoint(step)),
            target=next_step,
            collection_done=True,
            devices=[4, 5, 6, 7],
            new_episodes=info["accepted"],
            total_corrections=quota["total"],
            trained_corrections=trained,
            validation=curve[-1],
        )
    except Exception as exc:
        traceback.print_exc()
        status(step, "collect_interrupted", error=str(exc), training_paused=True)
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", type=int, nargs="?", choices=STEPS[1:], default=PAUSED)
    main(parser.parse_args().step)
