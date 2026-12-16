"""Camera and acknowledged controller traces. No robot imports, commands or speculative labels."""

import argparse
import csv
from datetime import datetime
from datetime import timezone  # Python 3.10 / ROS Humble
import getpass
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import uuid

import numpy as np

if __package__:
    from . import recap_excel
else:  # Standalone offline review via python recap_record.py <pending trial>.
    import recap_excel

CAPTURE_MOUNT = Path("/media/changan/RTL9210C")
TEMPLATE = Path(__file__).resolve().parents[2] / "ur10e_recap/record_template.json"


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def validate_server(server):
    path = Path(os.environ["PI05_CHECKPOINT"]).resolve()
    if (
        server.get("checkpoint_dir") != str(path)
        or server.get("training_config") != os.environ["PI05_POLICY_CONFIG"]
        or server.get("rtc_mode") != os.environ["PI05_RTC_VERSION"]
    ):
        raise RuntimeError("当前模型服务与选择的权重或 RTC 不一致，请检查模型窗格")


class PairFeed:
    """One camera connection per trial shared by the encoder and inference, never by two readers."""

    def __init__(self, camera, trial):
        self.camera = camera
        self.trial = trial
        self.error = None
        self.stop = threading.Event()
        self.frames = queue.Queue(maxsize=40)
        self.latest = None
        self.ready = threading.Condition()
        self.reader = threading.Thread(target=self.read, daemon=True)
        self.encoder = threading.Thread(target=self.encode, daemon=True)

    def start(self):
        self.encoder.start()
        self.reader.start()
        self.wait_next_pair(-1, timeout_sec=3)

    def check(self):
        if self.error:
            raise RuntimeError(f"录制故障 {self.error}") from self.error

    def read(self):
        try:
            pair = self.camera.latest_pair()
            while not self.stop.is_set():
                receipt = time.monotonic_ns()
                self.frames.put_nowait((pair, receipt))
                with self.ready:
                    self.trial.live_frame = int(pair.pair_sequence)
                    self.latest = pair
                    self.ready.notify_all()
                nxt = self.camera.wait_next_pair(pair.pair_sequence, timeout_sec=1)
                if nxt.pair_sequence != pair.pair_sequence + 1:
                    raise RuntimeError("camera stream skipped a pair")
                pair = nxt
        except Exception as exc:
            if not self.stop.is_set():
                self.error = exc
            self.stop.set()
            with self.ready:
                self.ready.notify_all()

    def latest_pair(self):
        self.check()
        return self.latest

    def wait_next_pair(self, last, timeout_sec):
        with self.ready:
            if not self.ready.wait_for(
                lambda: self.error or (self.latest is not None and self.latest.pair_sequence > last),
                timeout=timeout_sec,
            ):
                raise RuntimeError("recording camera timeout")
            self.check()
            return self.latest

    def encode(self):
        writers = {}
        try:
            import cv2  # noqa: PLC0415  # Pure inference does not require the video encoder.

            n = 0
            with (self.trial.folder / "frames.csv").open("x", newline="") as file:
                table = csv.writer(file)
                table.writerow(self.trial.schema["frames.csv"])
                while True:
                    try:
                        pair, receipt = self.frames.get(timeout=0.1)
                    except queue.Empty:
                        if self.stop.is_set() and not self.reader.is_alive():
                            break
                        continue
                    for key, frame in (("base", pair.opst_frame), ("wrist", pair.wrist_frame)):
                        image = frame.bgr
                        h, w, c = image.shape
                        if c != 3 or w * 3 != h * 4 or image.dtype != np.uint8:
                            raise RuntimeError("expected 4:3 BGR camera frames")
                        if key not in writers:
                            file_path = self.trial.folder / f"{key}.mp4"
                            out = cv2.VideoWriter(str(file_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
                            if not out.isOpened():
                                raise RuntimeError("mp4v encoder unavailable")
                            writers[key] = (out, image.shape)
                            if key == "base" and not cv2.imwrite(str(self.trial.folder / "start.jpg"), image):
                                raise RuntimeError("could not save initial view")
                        writer, shape = writers[key]
                        if shape != image.shape or not 0 < frame.capture_monotonic_ns <= receipt:
                            raise RuntimeError("invalid image sequence")
                        writer.write(image)
                        table.writerow(
                            [
                                self.trial.id,
                                key,
                                pair.pair_sequence,
                                frame.capture_monotonic_ns,
                                receipt,
                                f"{key}.mp4",
                                n,
                            ]
                        )
                    n += 1
            for key, (writer, _) in writers.items():
                writer.release()
                video = cv2.VideoCapture(str(self.trial.folder / f"{key}.mp4"))
                try:
                    if not video.isOpened() or int(video.get(cv2.CAP_PROP_FRAME_COUNT)) != n:
                        raise RuntimeError(f"{key}: incomplete video")
                finally:
                    video.release()
        except Exception as exc:
            self.error = exc
            self.stop.set()
        finally:
            for writer, _ in writers.values():
                writer.release()

    def close(self):
        self.stop.set()
        self.reader.join(timeout=2)
        self.encoder.join(timeout=8)
        if self.reader.is_alive() or self.encoder.is_alive():
            raise RuntimeError("recording threads did not stop")
        self.check()


class Trial:
    def __init__(
        self,
        root,
        case,
        split,
        server,
        prompt,
        offset,
        transform,
        steps,
        limit,
        operator=None,
        *,
        clock=time.monotonic_ns,
        origin="real",
    ):
        if not case.strip() or split not in ("train", "val") or len(server.get("model_sha256", "")) != 64:
            raise ValueError("需要摆位编号、数据划分和模型摘要")
        self.clock = clock
        self.root = Path(root).resolve()
        # The drive may have been disconnected between trials in a long-lived tmux session.
        if CAPTURE_MOUNT in self.root.parents and not CAPTURE_MOUNT.is_mount():
            raise RuntimeError(f"采集盘 {CAPTURE_MOUNT} 未挂载，已取消本轮录制")
        self.id = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex[:10]  # noqa: UP017
        self.folder = self.root / "pending" / self.id
        self.folder.mkdir(parents=True)
        self.schema = json.loads(TEMPLATE.read_text())
        self.meta = {
            **self.schema["meta.json"],
            "trial_id": self.id,
            "data_origin": origin,
            "train_allowed": origin == "real",
            "case_id": case.strip(),
            "split": split,
            "operator_id": operator or getpass.getuser(),
            "start_type": "home",
            "model_id": server["training_config"],
            "checkpoint_path": server["checkpoint_dir"],
            "task_prompt": prompt,
            "flange_to_tool": np.asarray(offset).tolist(),
            "rtc_version": server["rtc_mode"],
            "denoise_steps": server["rtc_denoise_steps"],
            "execute_steps": steps,
            "horizon": 50,
            "timeout_s": limit / 30,
            "start_ns": self.clock(),
            **{k: server[k] for k in ("model_sha256", "norm_stats_sha256", "training_config")},
        }
        write_json(self.folder / "meta.json", self.meta)
        self.transform = transform
        self.traces = []
        self.events = []
        self.chunks = []
        self.closed = None
        self.fault = None
        self.pair_id = None
        self.live_frame = None
        self.held = False
        self.first_failure = None
        self.end_ns = None
        self.event("record_start")

    def event(self, kind, **fields):
        self.events.append(
            {
                **dict.fromkeys(self.schema["events.jsonl"]),
                "trial_id": self.id,
                "timestamp_ns": self.clock(),
                "event_type": kind,
                "evidence_frame": self.live_frame,
                **fields,
            }
        )

    def prediction(self, observation, capture, requested, actions, returned):
        self.chunks.append(
            {
                "trial_id": self.id,
                "chunk_id": None,
                "observation_ns": round(capture * 1e9),
                "base_frame_id": self.pair_id,
                "wrist_frame_id": self.pair_id,
                "state_vector_7": observation["state"].tolist(),
                "request_ns": requested,
                "returned_ns": returned,
                "active_ns": None,
                "planned_delay_frames": observation.get("prefix_delay", 0),
                "actual_delay_frames": None,
                "prefix_actions": np.asarray(observation.get("prefix_actions", [])).tolist(),
                "predicted_actions_50x7": np.asarray(actions).tolist(),
                "status": "predicted",
            }
        )

    def submitted(self, sequence):
        self.chunks[-1].update(chunk_id=sequence, status="submitted")

    def ack(self, ack):
        kind = ack["kind"]
        if kind == "trace":
            if ack["command_id"] != len(self.traces) or ack["source"] not in ("human", "model"):
                self.fault = "missing or invalid controller sample"
            self.traces.append(ack)
        elif kind == "closed":
            self.closed = ack["count"]
            self.event("controller_closed", dropped_tail=ack["dropped"])
        elif kind in ("started", "discarded"):
            for c in reversed(self.chunks):
                if c["chunk_id"] == ack["seq"] and c["status"] == "submitted":
                    c.update(status=kind, actual_delay_frames=ack.get("offset"))
                    break
            else:
                self.fault = "unmatched controller plan"
        elif kind == "held":
            self.held = True
            self.event(
                "policy_stopped", old_source="model", new_source="hold", queue_action="flush", dropped=ack["dropped"]
            )
        elif kind == "manual_ready":
            self.event("correction_start", old_source="hold", new_source="human", queue_action="rebase")
        elif kind == "error":
            self.fault = ack["error"]

    def save(self, reason, *, error=None):
        self.end_ns = self.clock()
        error = error or self.fault
        if self.closed != len(self.traces) or not self.traces:
            error = error or "incomplete controller trace"
        if self.traces and self.traces[-1]["source"] == "human":
            self.event("correction_end", old_source="human", new_source="stop")
        self.event("end", reason=reason)
        for name, rows in (("applied.csv", []), ("telemetry.csv", [])):
            for i, r in enumerate(self.traces):
                t = r["timestamp_ns"]
                if name == "telemetry.csv":
                    rows.append([self.id, r["observation_ns"], *self.transform(r["state"]), "", ""])
                    continue
                if r["source"] == "model":
                    chunk = next(
                        (c for c in self.chunks if c["chunk_id"] == r["chunk_id"] and c["status"] == "started"), None
                    )
                    if chunk is None:
                        error = error or "controller chunk missing"
                    elif chunk["active_ns"] is None:
                        chunk["active_ns"] = t
                if i:
                    prev = self.traces[i - 1]
                    if prev["source"] == r["source"] and not 15_000_000 <= t - prev["timestamp_ns"] <= 55_000_000:
                        error = error or "command timing gap"
                following = self.traces[i + 1]["observation_ns"] if i + 1 < len(self.traces) else None
                rows.append(
                    [
                        self.id,
                        r["command_id"],
                        t,
                        r["source"],
                        r["chunk_id"],
                        r["action_index"],
                        *self.transform(r["applied"]),
                        following,
                        r["feedback_ns"],
                    ]
                )
            with (self.folder / name).open("x", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(self.schema[name] + (["feedback_ns"] if name == "applied.csv" else []))
                writer.writerows(rows)
        for name, lines in (("events.jsonl", self.events), ("chunks.jsonl", self.chunks)):
            with (self.folder / name).open("x") as file:
                for row in lines:
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        self.meta["session_id"] = self.traces[0]["session"] if self.traces else None
        write_json(self.folder / "meta.json", self.meta)
        human = sum(r["source"] == "human" for r in self.traces)
        if self.held and human == 0:
            error = error or "takeover did not produce controller samples"
        if len(self.traces) < 50:
            error = error or "less than 50 commands"
        if not any(self.traces[i]["source"] == self.traces[i + 49]["source"] for i in range(len(self.traces) - 49)):
            error = error or "no complete action window"
        self.outcome = {
            **self.schema["outcome.json"],
            "end_ns": self.end_ns,
            "terminal_reason": reason,
            "interventions": int(human > 0),
            "human_steps": human,
            "recorded_steps": len(self.traces),
            "control_error": error,
            "valid_for_comparison": False,
            "first_failure_frame": self.first_failure,
        }
        write_json(self.folder / "outcome.json", self.outcome)
        self.refresh_report()

    def refresh_report(self):
        # Never touch Excel during control, or let a report failure invalidate the raw recording.
        try:
            recap_excel.rebuild(self.root, self.meta.get("data_origin", "real"))
        except Exception as exc:
            print(f"回合已保存，Excel 更新失败，可从 {self.root} 重建。{exc}", file=sys.stderr)

    def review(self, success, *, approve=False, failure="", reviewer=None):
        result = self.outcome
        if self.folder.parent.name != "pending":
            raise ValueError("only pending episodes can be reviewed")
        if approve and result["human_steps"] < 50:
            raise ValueError("short intervention: no complete human window")
        assisted = result["interventions"] > 0
        if result["control_error"] or type(success) is not bool or (approve and not assisted):
            raise ValueError("invalid review")
        result.update(
            autonomous_success=success and not assisted,
            assisted_success=success and assisted,
            corrections_approved=bool(assisted and approve),
            first_failure_code=failure or None,
            valid_for_comparison=True,
            reviewer=reviewer or self.meta["operator_id"],
        )
        write_json(self.folder / "outcome.json", result)
        dest = self.root / "reviewed" / self.id
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.folder.rename(dest)
        self.folder = dest
        self.refresh_report()

    def prompt_review(self):
        print(
            f"\n回合 {self.id} 已保存到 {self.folder}，控制器回读 {self.outcome['recorded_steps']} 帧，人工 {self.outcome['human_steps']} 帧。"
        )
        if self.outcome["control_error"]:
            print("本轮只用于诊断", self.outcome["control_error"])
            return
        outcome = input("本轮最终结果 [y 成功 / n 失败 / 其他 待复核] ").strip().lower()
        if outcome not in ("y", "n"):
            return
        failure = input("首次问题 [空抓/掉落/碰沿/倾倒/其他，正常留空] ").strip()
        approve = False
        if self.outcome["interventions"] and self.outcome["human_steps"] < 50:
            print("本次人工段不足 50 帧，保留原始记录，不生成纠偏训练窗口。")
        elif self.outcome["interventions"]:
            print("人工段若有明显犹豫、反复试探或对不准，直接回车。会保留回合结果，不用这段动作训练。")
            approve = input("已复核整段人工纠偏，可作正例？[y/N] ").strip().lower() == "y"
        self.review(outcome == "y", approve=approve, failure=failure)
        print("已归档", self.folder)

    @classmethod
    def pending(cls, path):
        """Reopen the outcome of a finalized pending trial without contacting any device."""
        path = Path(path).resolve()
        if path.parent.name != "pending":
            raise ValueError("expected <root>/pending/<trial_id>")
        trial = cls.__new__(cls)
        trial.folder = path
        trial.root = path.parents[1]
        trial.id = path.name
        trial.meta = json.loads((path / "meta.json").read_text())
        trial.outcome = json.loads((path / "outcome.json").read_text())
        if trial.meta["trial_id"] != trial.id or trial.outcome["valid_for_comparison"]:
            raise ValueError("invalid or already reviewed episode")
        return trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复核已落盘的待确认回合。不会连接设备。")
    parser.add_argument("pending", type=Path)
    Trial.pending(parser.parse_args().pending).prompt_review()
