"""Read a Stage 2 JSONL snapshot or run a deterministic local demonstration."""

import argparse
import math
from pathlib import Path
import sys
import threading
import webbrowser

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.viz_server import VizServer
from openpi.rlt.stage2.viz_server import motion
from openpi.rlt.stage2.viz_server import playback
from openpi.rlt.stage2.viz_server import read_events


def demo_motion(t, version, *, clip=False):
    def pose(i):
        u = i / 78
        return [
            0.5 + 0.21 * u,
            -0.18 + 0.12 * u,
            0.32 - 0.071 * math.sin(math.pi * u),
            3.08,
            0.12 * u,
            0.12,
            0.78 - 0.6 * min(1, max(0, u * 6 - 3)),
        ]

    state = pose(t)
    ref = np.array([pose(t + 1 + i) for i in range(10)])
    raw = ref.copy()
    u = np.arange(1, 11) / 10 * (0.82 + 0.17 * math.sin(t / 7))
    raw[:, 0] -= 0.0015 * version * u
    raw[:, 1] += 0.003 * version * u
    raw[:, 2] += 0.0008 * version * u
    raw[:, 4] += 0.01 * version * u
    raw[:, 6] -= 0.016 * version * u
    limits = SafetyConfig()
    if clip:
        raw[:, 2] += limits.max_step_m + 0.01
    return motion(
        state,
        ref,
        raw,
        ref if clip else raw,
        "translation" if clip else None,
        limits=[1000 * limits.max_step_m, limits.max_step_rad],
        workspace=[[0.22, 0.87], [-0.34, 0.35], [0.06, 0.57]],
    )


def demo():
    rng = np.random.default_rng(123)
    prev = None
    frame = 0
    for v, wins in enumerate((1, 2, 3, 4, 2)):
        step = 60 * v
        yield {"type": "version", "update_step": step, "path": "demo / v" + str(v), "command": None}
        for i in range(step - 59, step + 1) if step else ():
            loss = 0.23 * math.exp(-i / 57) + 0.009
            q = 0.76 * (1 - math.exp(-i / 95)) - 0.12 * int(v == 4)
            yield {
                "type": "update",
                "update_step": step,
                "step": i,
                "critic1": loss * rng.uniform(0.8, 1.1),
                "critic2": loss * rng.uniform(0.9, 1.25),
                "q1": q + rng.normal(0, 0.02),
                "q2": q + rng.normal(0, 0.025),
                "target_q": q + 0.04,
                "actor_loss": -q + rng.normal(0, 0.04) if not i % 2 else None,
                "bc_loss": 0.014 * v + rng.normal(0, 0.005) if not i % 2 else None,
            }
        new = dict(demo_motion(29, v), q=[0.11, 0.31, 0.51, 0.72, 0.61][v], update_step=step)
        prev = prev or new
        yield {
            "type": "probe_diff",
            "update_step": step,
            "probe": 1,
            "prev": prev,
            "new": new,
            "delta_prev": prev["delta"],
            "delta_new": new["delta"],
            "q_prev": prev["q"],
            "q_new": new["q"],
            "q_change": new["q"] - prev["q"],
        }
        prev = new
        for ep in range(4):
            for t in range(0, 70, 2):
                clip = bool(v and (t == 28 or (v == 4 and t % 18 == 0)))
                yield dict(type="step", update_step=step, time=frame / 12, **demo_motion(t, v, clip=clip))
                frame += 1
            yield {
                "type": "episode",
                "update_step": step,
                "success": ep < wins,
                "intervention": ep == 0 and v in (1, 4),
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("log", nargs="?", type=Path)
    src.add_argument("--demo", action="store_true")
    parser.add_argument("--save", type=Path, help="Write demo JSONL to a new file")
    parser.add_argument("--host", "--viz-host", default="127.0.0.1")
    parser.add_argument("--port", "--viz-port", type=int, default=8090)
    parser.add_argument("--open", action="store_true", help="Open a local browser")
    args = parser.parse_args()
    if args.save and not args.demo:
        parser.error("--save requires --demo")
    events = demo() if args.demo else read_events(args.log)
    lines = list(playback(events))
    if args.save:
        with args.save.open("x") as out:
            for line in lines[:-1]:
                out.write(line + "\n")
    server = VizServer(args.host, args.port, replay=lines, mode="demo" if args.demo else "replay").start()
    url = f"http://{args.host}:{server.port}/"
    print(url, flush=True)
    try:
        if args.open:
            webbrowser.open(url)
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == "__main__":
    main()
