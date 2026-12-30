"""Local-only, hardware-free MuJoCo operator practice. No ROS, serial or policy server imports."""

import argparse
import base64
from contextlib import ExitStack
from contextlib import suppress
import csv
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
from queue import Empty
from queue import Queue
from threading import Thread
import time
import traceback

import av
import cv2
from drill_scene import FPS
from drill_scene import HERE
from drill_scene import Workcell
import numpy as np
from ur_capture.gello_capture import is_gripper_closed
from ur_capture.recap_record import Trial
from ur_capture.recap_record import write_json

from openpi.training.recap import PROMPT

CASES = {"M4": "Mix 4000 · 07", "M8": "Mix 8000 · 07", "S6": "Sim 6000 · 05"}
JOG = {"x+", "x-", "y+", "y-", "up", "down", "ccw", "cw", "open", "close", "hold"}


def jpeg(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return base64.b64encode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 91])[1]).decode()


class Video:
    def __init__(self, trial):
        self.trial = trial
        self.files = []
        self.frames = (trial.folder / "frames.csv").open("x", newline="")
        self.table = csv.writer(self.frames)
        self.table.writerow(trial.schema["frames.csv"])
        for key in ("base", "wrist"):
            out = av.open(str(trial.folder / f"{key}.mp4"), "w")
            stream = out.add_stream("libx264", rate=FPS)
            stream.width = 224
            stream.height = 168
            stream.pix_fmt = "yuv420p"
            stream.options = {"preset": "ultrafast", "crf": "16", "threads": "1"}
            self.files.append((key, out, stream))

    def add(self, n, stamp, rgb):
        if n == 0:
            cv2.imwrite(str(self.trial.folder / "start.jpg"), rgb[0][:, :, ::-1])
        for (key, out, stream), arr in zip(self.files, rgb, strict=True):
            out.mux(stream.encode(av.VideoFrame.from_ndarray(arr, format="rgb24")))
            self.table.writerow([self.trial.id, key, n, stamp, stamp, f"{key}.mp4", n])

    def close(self):
        for _, out, stream in self.files:
            out.mux(stream.encode())
            out.close()
        self.frames.close()


class Exercise:
    def __init__(self, root, code="M4"):
        self.root = root
        self.resources = ExitStack()
        self.speed = 1.0
        self.reset(code)

    def reset(self, code):
        if code not in CASES:
            raise ValueError("未知场景")
        self.resources.close()
        with np.load(HERE / "drills" / f"{code}.npz", allow_pickle=False) as z:
            self.z = dict(z)
        self.code = code
        self.cell = Workcell(self.z, self.resources)
        self.obs = self.cell.observe()
        self.mode = "ready"
        self.tick = 0
        self.task = None
        self.phase = "等待开始"
        self.who = "model"
        self.log = None
        self.stats = {}
        self.expert_steps = 0
        self.hand = None
        self.reviewed = False
        self.note = ""
        self.history = []
        self.guided = code == "M4"
        self.due = 0.0
        self.triggers = {int(n): i for i, n in enumerate(self.z["start"])}

    def clock(self):
        return 1_000_000_000 + round(self.tick * 1e9 / FPS)

    def start(self):
        source = {
            "training_config": str(self.z["config"]),
            "model_sha256": str(self.z["model_sha256"]),
            "checkpoint_dir": "recorded/" + self.code,
            "norm_stats_sha256": str(self.z["norm_sha256"]),
            "rtc_mode": "v2",
            "rtc_denoise_steps": 10,
        }
        self.log = Trial(
            self.root,
            "sim_" + str(self.z["case"]),
            "train",
            source,
            PROMPT,
            np.zeros(6),
            np.asarray,
            20,
            900,
            operator="simulation",
            clock=self.clock,
            origin="mujoco",
        )
        self.log.meta.update(
            scene_sha256=str(self.z["scene_sha256"]),
            seed=int(self.z["policy_seed"]),
            start_type="home",
            clock="mujoco_30hz",
            policy_source="recorded_rtc_actions",
        )
        write_json(self.log.folder / "meta.json", self.log.meta)
        self.video = Video(self.log)
        self.mode = "auto"
        self.phase = "模型动作回放"

    def step(self):
        t = self.tick
        log = self.log
        log.live_frame = log.pair_id = t
        stamp = self.clock()
        pre = None
        if self.mode == "auto":
            if t in self.triggers:
                k = self.triggers[t]
                delay = int(self.z["delay"][k])
                prefix = (
                    []
                    if not delay
                    else self.z["chunks"][
                        k - 1, t - int(self.z["start"][k - 1]) : t - int(self.z["start"][k - 1]) + delay
                    ]
                )
                observation = {"state": self.obs[2], "prefix_delay": delay, "prefix_actions": prefix}
                log.prediction(observation, stamp / 1e9, stamp, self.z["chunks"][k], stamp + round(delay * 1e9 / FPS))
                log.submitted(k)
            k = int(self.z["active"][t])
            index = int(self.z["idx"][t])
            if index == self.z["delay"][k]:
                log.ack({"kind": "started", "seq": k, "offset": index})
            action = self.z["chunks"][k, index]
            pre = float(self.z["pre"][t])
            who = "model"
        elif self.task is not None:
            try:
                self.phase, action = next(self.task)
            except StopIteration:
                self.task = None
                self.mode = "manual"
                self.phase = "等待手动输入"
                return
            k, index = None, t - self.hand
            who = self.who
            if who == "expert":
                self.expert_steps += 1
        else:
            return
        applied, self.stats = self.cell.step(action, t, pre)
        self.video.add(t, stamp, self.obs[:2])
        self.history.append((self.obs[0], self.obs[1], who))
        log.ack(
            {
                "kind": "trace",
                "command_id": t,
                "source": "model" if who == "model" else "human",
                "session": log.id,
                "state": self.obs[2].tolist(),
                "observation_ns": stamp,
                "timestamp_ns": stamp,
                "feedback_ns": stamp + round(1e9 / FPS),
                "applied": applied.tolist(),
                "chunk_id": k,
                "action_index": index,
            }
        )
        self.tick += 1
        log.live_frame = self.tick - 1
        self.obs = self.cell.observe()
        if self.success():
            self.end("success")
        elif self.tick >= 900 or (self.mode == "auto" and self.tick == len(self.z["active"])):
            self.end("timeout")
        elif self.mode == "auto" and self.guided and self.tick == 80:
            self.mode = "paused"
            self.phase = "抓取前暂停"

    def success(self):
        return self.cell.checks.first_lift_s is not None and self.cell.checks.stable_s >= 0.25

    def end(self, reason, error=None):
        self.task = None
        self.mode = "review"
        self.phase = "等待判分"
        self.video.close()
        log = self.log
        log.ack({"kind": "closed", "count": len(log.traces), "dropped": 0})
        log.meta.update(virtual_operator=True, assist_frames=self.expert_steps)
        log.save(reason, error=error)
        # Preserve an explicit per-step provenance alongside the real recorder's two control owners.
        with (log.folder / "sim_sources.csv").open("x", newline="") as file:
            table = csv.writer(file)
            table.writerow(["command_id", "simulation_source"])
            table.writerows((i, row[2]) for i, row in enumerate(self.history))
        log.outcome.update(
            sim_success=bool(self.success()),
            simulation_only=True,
            expert_steps=self.expert_steps,
            stable_seconds=float(self.cell.checks.stable_s),
        )
        write_json(log.folder / "outcome.json", log.outcome)
        self.note = log.outcome["control_error"] or ""

    def command(self, cmd, params):
        self.note = ""
        mode = self.mode
        if cmd == "speed":
            speed = float(params["value"])
            if speed in (0.25, 0.5, 1.0, 2.0):
                self.speed = speed
            return
        if cmd in ("reset", "case") and mode in ("ready", "review", "saved"):
            self.reset(params.get("code", self.code))
        elif cmd == "start" and mode == "ready":
            self.guided = self.code == "M4" and params.get("guided", True)
            self.start()
        elif cmd == "pause" and mode in ("auto", "paused"):
            self.mode = "paused" if mode == "auto" else "auto"
            self.phase = "已暂停" if self.mode == "paused" else "模型动作回放"
        elif cmd == "press" and mode in ("auto", "paused", "manual", "moving") and self.tick:
            self.log.toggle_hard_press()
        elif cmd == "flag" and mode in ("auto", "paused", "held", "manual", "moving"):
            if self.log.first_failure is None:
                self.log.first_failure = max(0, self.tick - 1)
                self.log.event("failure_mark")
        elif cmd == "take" and mode in ("auto", "paused") and self.tick > 0:
            self.log.event("takeover_request")
            self.log.ack({"kind": "held", "dropped": 0})
            self.mode = "held"
            self.phase = "确认接管"
        elif cmd == "arm" and mode == "held":
            if is_gripper_closed(float(params["grip"]) / 100) != self.grip_closed():
                raise ValueError("请让虚拟扳机与夹爪的开关状态一致")
            self.hand = self.tick
            self.mode = "manual"
            self.phase = "等待手动输入"
            self.log.ack({"kind": "manual_ready"})
        elif cmd in JOG | {"guide"} and mode == "manual":
            self.who = "expert" if cmd == "guide" else "keyboard"
            self.log.event("sim_input", input=cmd, device=self.who)
            self.task = self.cell.guide() if cmd == "guide" else self.cell.jog(cmd)
            self.mode = "moving"
        elif cmd == "stop" and mode in ("auto", "paused", "held", "manual", "moving"):
            self.end("stopped")
        elif cmd == "review" and mode == "review" and not self.log.outcome["control_error"]:
            label = params["success"]
            if type(label) is not bool:
                raise ValueError("请选择最终结果")
            self.log.outcome["simulation_review"] = bool(params.get("approve", False))
            self.log.review(
                label,
                approve=bool(params.get("approve", False)) and not self.expert_steps,
                failure=str(params.get("failure", ""))[:100],
                reviewer="simulation",
            )
            self.reviewed = True
            self.mode = "saved"
            self.phase = "仿真回合已归档"
        else:
            raise ValueError("当前阶段不支持此操作")

    def grip(self):
        return round(100 * float(self.cell.data.ctrl[6]) / 255, 1)

    def grip_closed(self):
        return is_gripper_closed(self.grip() / 100)

    def snapshot(self):
        delta, yaw, _ = self.cell.offsets()
        log = self.log
        checks = self.cell.checks
        return {
            "mode": self.mode,
            "code": self.code,
            "cases": CASES,
            "phase": self.phase,
            "tick": self.tick,
            "seconds": round(self.tick / FPS, 2),
            "speed": self.speed,
            "grip": self.grip(),
            "grip_closed": self.grip_closed(),
            "hand": self.hand,
            "xy": np.round(delta, 2).tolist(),
            "yaw": round(float(yaw), 1),
            "err": round(float(np.linalg.norm(delta)), 2),
            "z": round(float(self.obs[2][2]) * 1000, 1),
            "flag": None if not log else log.first_failure,
            "press_open": bool(log and log.hard_press_open),
            "success": bool(self.success()),
            "lift": checks.first_lift_s is not None,
            "touch": bool(self.stats.get("both_pads_touching")),
            "inside": bool(self.stats.get("inside_target_cell")),
            "stable": round(checks.stable_s, 3),
            "expert": self.expert_steps,
            "events": []
            if not log
            else [
                {
                    "type": v["event_type"],
                    "frame": v["evidence_frame"] if v["event_type"].startswith("hard_press_")
                    else round((v["timestamp_ns"] - 1e9) * FPS / 1e9),
                    "detail": v.get("input"),
                }
                for v in log.events[-10:]
            ],
            "path": str(log.folder) if log else None,
            "note": self.note,
            "outcome": getattr(log, "outcome", None),
            "images": [jpeg(im) for im in self.obs[:2]],
        }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send_data(self, data, kind="application/json", code=200):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        with suppress(ConnectionResetError, BrokenPipeError):
            self.wfile.write(data)

    def authorized(self):
        return self.headers.get("Host") == self.server.host and self.headers.get("Origin") in (
            None,
            "http://" + self.server.host,
        )

    def do_GET(self):
        if not self.authorized():
            return self.send_error(403)
        if self.path == "/":
            return self.send_data((HERE / "rehearse.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/state":
            self.server.seen = time.monotonic()
            return self.send_data(self.server.state)
        if self.path.startswith("/frame/") and self.path[7:].isdigit():
            try:
                a, b, who = self.server.lab.history[int(self.path[7:])]
            except IndexError:
                return self.send_error(404)
            return self.send_data(json.dumps({"images": [jpeg(a), jpeg(b)], "source": who}).encode())
        self.send_error(404)
        return None

    def do_POST(self):
        if not self.authorized() or self.path != "/action" or self.headers.get("Content-Type") != "application/json":
            return self.send_error(403)
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size < 2048:
                raise ValueError
            obj = json.loads(self.rfile.read(size))
            if not isinstance(obj, dict) or not isinstance(obj.get("cmd"), str):
                raise ValueError
            reply = Queue(maxsize=1)
            self.server.messages.put((obj, reply), timeout=1)
            result = reply.get(timeout=15)
            return self.send_data(result)
        except (KeyError, ValueError, TypeError, Empty):
            self.send_error(400)


def serve(lab, port):
    host = "127.0.0.1"
    with ThreadingHTTPServer((host, port), Handler) as web:
        web.host = f"{host}:{web.server_port}"
        web.state = json.dumps(lab.snapshot()).encode()
        web.lab = lab
        web.messages = Queue(maxsize=10)
        web.seen = time.monotonic()
        Thread(target=web.serve_forever, daemon=True).start()
        print(f"http://{web.host}/", flush=True)
        while True:
            running = lab.mode in ("auto", "moving") and time.monotonic() - web.seen < 2
            try:
                msg, reply = web.messages.get(timeout=max(0, lab.due - time.monotonic()) if running else 0.2)
            except Empty:
                try:
                    if not running:
                        continue
                    lab.due = time.monotonic() + 1 / (lab.speed * FPS)
                    lab.step()
                except Exception as exc:
                    traceback.print_exc()
                    lab.end("sim_error", str(exc))
                reply = None
            else:
                try:
                    lab.command(msg["cmd"], msg)
                except (ValueError, KeyError, TypeError) as exc:
                    lab.note = str(exc)
            web.state = json.dumps(lab.snapshot(), allow_nan=False).encode()
            if reply is not None:
                reply.put(web.state)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path.home() / "yellow-recap-sim")
    parser.add_argument("--port", type=int, default=8768)
    parser.add_argument("--case", choices=CASES, default="M4")
    args = parser.parse_args()
    lab = Exercise(args.output, args.case)
    try:
        serve(lab, args.port)
    finally:
        lab.resources.close()
