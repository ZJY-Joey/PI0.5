"""Re-render matched views from the original V3 validation set without modifying demos."""

import argparse
from pathlib import Path

import numpy as np
from render import frames
from render import setup

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("source", type=Path, help="Calibrated V3 directory containing sim/1000.npz etc.")
parser.add_argument("output", type=Path, help="New output .npz file")
args = parser.parse_args()
if args.output.exists() or args.output.suffix != ".npz":
    parser.error("Provide a new .npz path")
m, r = setup()
images = []
state = []
prefix = []
labels = []
try:
    for ep in [1000, 1001, 1002, 1003]:
        with np.load(args.source / "sim" / f"{ep}.npz") as f:
            x = dict(f)
        if x["mode"] != "direct" or "align" not in x["phase"]:
            raise ValueError("Use the original V3 direct trajectories as a common reference")
        i = np.flatnonzero(x["phase"] == "align")[0] - 10
        print(ep, i, x["truth"][0, :3])
        for phase, frame, deltas in [
            ("start", 0, [0.15, 0.27, -0.2]),
            ("tray_y", i, [-0.010, 0.010, -0.0431, 0.0431]),
            ("tray_x", i, [-0.010, 0.010, -0.0356, 0.0356]),
        ]:
            for val in deltas:
                sample = {**x, "q": x["q"].copy(), "tray": x["tray"].copy()}
                if phase == "start":
                    sample["q"][frame, 12:14] = [-0.736, val]
                else:
                    sample["tray"][int(phase == "tray_y")] += val
                pair = np.stack(list(frames(m, r, sample, [frame])))
                images.append(np.pad(pair, ((0, 0), (28, 28), (0, 0), (0, 0))))
                labels.append((ep, phase, round(val * 1000, 1)))
                state.append(x["state"][frame])
                prefix.append(x["actions"][frame : frame + 50])
finally:
    r.close()
np.savez_compressed(args.output, images=images, state=state, actions=prefix, labels=labels)
