"""RECAP for the original 30 Hz CBR client. No commands are sent by this module."""

import contextlib
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid

from ur_capture.recap_control import RecapControl
from ur_capture.recap_labels import RecordingSession
from ur_capture.recap_record import CAPTURE_MOUNT
from ur_capture.recap_record import PairFeed
from ur_capture.recap_record import Trial
from ur_capture.recap_record import write_json


def local_time():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def model_info():
    """Bind the episode to the converted model actually served by the selected process."""
    pid = int(os.environ["CBR_RECAP_SERVER_PID"])
    argv = Path(f"/proc/{pid}/cmdline").read_bytes().decode().split("\0")
    run = Path(argv[argv.index("--run-dir") + 1])
    checkpoint = argv[argv.index("--checkpoint") + 1]
    hashes = json.loads((run / "checksums.json").read_text())
    for name in ("config.json", "norm_stats.json"):
        if hashlib.sha256((run / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"Invalid CBR cache entry: {name}")
    cfg = json.loads((run / "config.json").read_text())
    source = Path(os.environ["CBR_RECAP_SOURCE"]).resolve(strict=True)
    sums = dict(line.split(maxsplit=1)[::-1] for line in (source / "SHA256SUMS").read_text().splitlines() if line)
    if (
        source != Path(cfg["source_checkpoint"]).resolve()
        or not (source / "model.safetensors").is_file()
        or sums["model.safetensors"] != cfg["source_sha256"]
        or checkpoint != "full76.safetensors"
        or not (run / checkpoint).is_file()
        or hashes["norm_stats.json"] not in sums.values()
    ):
        raise ValueError("CBR 服务权重与原始权重不匹配")
    return {
        "training_config": cfg["experiment_name"],
        "checkpoint_dir": str(source),
        "model_sha256": cfg["source_sha256"],
        "norm_stats_sha256": hashes["norm_stats.json"],
        "rtc_mode": "v2",
        "rtc_denoise_steps": int(argv[argv.index("--num-steps") + 1]),
        "task_prompt": cfg["task_prompt"],
        "cbr_checkpoint": str(run / checkpoint),
        "cbr_checkpoint_sha256": hashes[checkpoint],
        "base_weights": cfg["base_weights"],
    }


class CbrRecap:
    def __init__(self):
        self.server = model_info()
        self.root = Path(os.environ["CBR_RECAP_ROOT"]).resolve(strict=True)
        if CAPTURE_MOUNT in self.root.parents and not CAPTURE_MOUNT.is_mount():
            raise RuntimeError("采集盘未挂载")
        if not os.access(self.root, os.W_OK):
            raise PermissionError(self.root)
        self.step = Path(self.server["checkpoint_dir"]).name
        self.recording = RecordingSession.start(
            self.server, session_id=os.environ["CBR_RECAP_SESSION"], weight=f"CBR V2 full76/{self.step}"
        )
        self.trial = None
        self.feed = None
        self.control = None
        self.lock = threading.Lock()
        self.incoming = None
        self.start = None

    def validate(self, args):
        if (
            args.dry_run
            or args.observe_only
            or not args.home_first
            or args.keep_robot_tcp
            or args.rtc_mode != "trained"
            or args.fps != 30
            or args.action_horizon != 50
            or args.num_steps != self.server["rtc_denoise_steps"]
            or args.prompt != self.server["task_prompt"]
        ):
            raise ValueError("CBR RECAP requires the verified 30 Hz full76 live configuration")

    def begin(self, args, driver, camera, transform):
        self.start = time.monotonic()
        self.trial = trial = Trial(
            self.root,
            f"auto_{uuid.uuid4().hex[:12]}",
            "train",
            self.server,
            args.prompt,
            args.tcp_offset,
            transform,
            args.execution_horizon,
            args.max_steps,
            recording=self.recording,
            auto_audit=True,
        )
        trial.meta.update(
            backend="cbr",
            rtc_queue="AsyncRTCActionQueue",
            recording_hz=30,
            policy_control_hz=30,
            checkpoint_step=int(self.step),
            checkpoint_file="model.safetensors",
            execution_horizon=args.execution_horizon,
            recording_started_at=local_time(),
            case_id_source="automatic",
            **{k: self.server[k] for k in ("cbr_checkpoint", "cbr_checkpoint_sha256", "base_weights")},
        )
        write_json(trial.folder / "meta.json", trial.meta)
        self.control = RecapControl(driver, self.emit, None, None, None, None)
        self.feed = PairFeed(camera, trial)
        self.feed.start()
        print(f"RECAP 录制中  {trial.id}  {trial.meta['recording_started_at']}", flush=True)
        return self.feed

    def emit(self, kind, **fields):
        self.trial.ack({"kind": kind, "session": self.trial.id, **fields})

    def commit(self, queue, chunk, cid, cursor, obs, prefix, delay, requested):
        # Serialize the queue swap and its receipt with pop. Only the control thread journals.
        returned = time.monotonic_ns()
        with self.lock:
            info = queue.commit_new_chunk(chunk, cid, cursor)
            if info["accepted"]:
                self.incoming = (chunk, obs, prefix, delay, requested, returned, info["actual_delay"])
            return info

    def pop(self, queue, tick):
        with self.lock:
            action = queue.pop_action()
            incoming, self.incoming = self.incoming, None
        if incoming is not None:
            chunk, obs, prefix, delay, requested, returned, offset = incoming
            self.index = offset
            self.seq = len(self.trial.chunks)
            self.trial.pair_id = int(obs["cam_meta"]["pair_sequence"])
            self.trial.prediction(
                {
                    "state": obs["state"],
                    "prefix_delay": delay,
                    "prefix_actions": [] if prefix is None else prefix[:delay],
                },
                obs["capture_time"],
                round(requested * 1e9),
                chunk,
                returned,
            )
            self.trial.submitted(self.seq)
            self.emit(
                "started",
                seq=self.seq,
                offset=offset,
                control_tick=tick,
                lead_ticks=delay,
                elapsed_ticks=offset,
                delay_overrun_ticks=max(0, offset - delay),
                backend_latency_ms=(returned - requested * 1e9) / 1e6,
            )
        if action is not None:
            self.action_index = min(self.index, 49)
            self.index += 1
        return action

    def confirm(self):
        self.feed.check()
        if not self.control.confirm():
            raise RuntimeError("未收到下一帧 RTDE 回读")

    def before_send(self, snapshot):
        receiver = self.control.driver._rtde_receive  # noqa: SLF001
        self.observation = (time.monotonic_ns(), snapshot[0].tolist())
        self.stamp = receiver.getTimestamp()
        self.dispatch = time.monotonic()

    def sent(self, accepted, reason):
        if not accepted:
            self.trial.fault = f"CBR target rejected: {reason}"
            return
        self.control.dispatched(self.observation, self.dispatch, self.seq, self.action_index, self.stamp)

    def finish(self, reason, error):
        trial = self.trial
        if trial is None:
            return
        trial.meta.update(recording_ended_at=local_time(), recording_duration_s=round(time.monotonic() - self.start, 3))
        if self.feed:
            try:
                self.feed.close()
            except Exception as exc:
                error = error or str(exc)
        dropped = int(self.control is not None and self.control.pending is not None)
        self.emit("closed", count=len(trial.traces), dropped=dropped)
        trial.save(reason, error=error)
        print(f"RECAP  {trial.meta['recording_started_at']} → {trial.meta['recording_ended_at']}  {trial.folder}")
        if not error and sys.stdin.isatty():
            with contextlib.suppress(EOFError):
                trial.prompt_review()


if __name__ == "__main__":
    recorder = CbrRecap()
    print("RECAP 已启用  " + recorder.recording.describe(recorder.server["model_sha256"]))
    print(f"录制目录  {recorder.root}")
