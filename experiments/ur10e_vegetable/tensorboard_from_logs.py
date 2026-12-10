"""Stream OpenPI training and validation logs into the project's TensorBoard."""

import argparse
import ast
from contextlib import ExitStack
import logging
import math
from pathlib import Path
import re
import time

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from tensorboard.compat.proto.event_pb2 import Event
from tensorboard.compat.proto.summary_pb2 import Summary
from tensorboard.summary.writer.event_file_writer import EventFileWriter

_NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_UPDATE = re.compile(rf"\b(\d+)/\d+ \[.*loss=({_NUMBER}), lr=({_NUMBER}), step=\1\]")
_INTERVAL = re.compile(rf"\bstep=(\d+) loss=({_NUMBER}) lr={_NUMBER}(?: grad_norm=({_NUMBER}))?")
_VALIDATION = re.compile(r"\bStep (\d+) validation: (\{.*\})")


def records(line):
    if match := _UPDATE.search(line):
        step, loss, lr = match.groups()
        yield int(step), {"train/loss_per_step": float(loss), "train/lr": float(lr)}
    elif match := _INTERVAL.search(line):
        step, loss, grad_norm = match.groups()
        metrics = {"train/loss": float(loss)}
        if grad_norm is not None:
            metrics["train/grad_norm"] = float(grad_norm)
        yield int(step) + 1, metrics
    elif match := _VALIDATION.search(line):
        step, values = match.groups()
        try:
            metrics = ast.literal_eval(values)
        except (SyntaxError, ValueError):
            logging.warning("Could not parse validation metrics at step %s", step)
            return
        yield int(step), {f"val/{key.removeprefix('val_')}": value for key, value in metrics.items() if key != "step"}


class Run:
    def __init__(self, directory, logdir, resources):
        self.directory = directory
        self.offset = 0
        output = logdir / directory.name
        self.last_written = {}
        if output.is_dir():
            history = EventAccumulator(str(output), size_guidance={"scalars": 0}).Reload()
            self.last_written = {
                tag: max(point.step for point in history.Scalars(tag)) for tag in history.Tags()["scalars"]
            }
        self.writer = EventFileWriter(str(output))
        resources.callback(self.writer.close)

    def update(self):
        with (self.directory / "train.log").open(errors="replace") as stream:
            stream.seek(self.offset)
            while (line := stream.readline()).endswith("\n"):
                self.offset = stream.tell()
                for step, metrics in records(line):
                    values = []
                    for tag, value in metrics.items():
                        if step > self.last_written.get(tag, -1) and math.isfinite(value):
                            values.append(Summary.Value(tag=tag, simple_value=value))
                            self.last_written[tag] = step
                    if values:
                        self.writer.add_event(Event(wall_time=time.time(), step=step, summary=Summary(value=values)))
        self.writer.flush()

    def finished(self):
        state = (self.directory / "status").read_text().partition("\t")[2].strip()
        return state.startswith(("completed", "failed", "superseded"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logdir", type=Path, required=True)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()

    with ExitStack() as resources:
        runs = [Run(path, args.logdir, resources) for path in args.runs]
        while runs:
            active = []
            for run in runs:
                finished = run.finished()
                run.update()
                if not finished:
                    active.append(run)
            runs = active
            if runs:
                time.sleep(15)


if __name__ == "__main__":
    main()
