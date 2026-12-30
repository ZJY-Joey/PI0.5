"""Camera and acknowledged controller traces. No robot imports, commands or speculative labels."""

import argparse
from bisect import bisect_right
import csv
from dataclasses import asdict
from datetime import datetime
from datetime import timezone  # Python 3.10 / ROS Humble
import fcntl
import getpass
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

if __package__:
    from . import recap_excel
    from . import recap_storage as storage
    from .recap_labels import RecordingSession
else:  # Standalone offline review via python recap_record.py <pending trial>.
    import recap_excel
    from recap_labels import RecordingSession
    import recap_storage as storage

CAPTURE_MOUNT = Path("/media/changan/RTL9210C")
TEMPLATE = Path(__file__).resolve().parents[2] / "ur10e_recap/record_template.json"


write_json = storage.write_json

REVIEW_LABELS = ("空抓", "干净", "碰沿", "硬摁", "掉落", "倾倒", "超时", "其他")
REVIEW_MENU = " / ".join(f"{i} {label}" for i, label in enumerate(REVIEW_LABELS, 1))


def review_label(text):
    """Normalize existing field spellings and numbered choices. Keep other operator text intact."""
    label = (text or "").strip()
    for i, value in enumerate(REVIEW_LABELS, 1):
        if label == str(i):
            return value
    if label in {"硬按", "硬摁进去", "硬按进去", "硬是按进去的", "硬是摁进去的", "硬按进去的", "硬摁进去的"}:
        return "硬摁"
    return label


def schedule_audit(root):
    try:
        script = TEMPLATE.with_name("exit_audit.py")
        subprocess.run([sys.executable, str(script), "--exit", str(root)], check=True, timeout=5)
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"后台验收未提交，将在下次启动时重试。{exc}", file=sys.stderr)


class CaptureSignals:
    """Cooperative shutdown. Do not run disk I/O or interrupt backend cleanup in a signal handler."""

    def __init__(self):
        self.received = None
        self.previous = {}

    def request(self, signum, _frame):
        self.received = self.received or signal.Signals(signum).name

    def __enter__(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            self.previous[sig] = signal.signal(sig, self.request)
        return self

    def check(self):
        if self.received:
            raise KeyboardInterrupt(self.received)

    def __exit__(self, *_exc):
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)


def validate_server(server):
    path = Path(os.environ["PI05_CHECKPOINT"]).resolve()
    if (
        server.get("checkpoint_dir") != str(path)
        or server.get("training_config") != os.environ["PI05_POLICY_CONFIG"]
        or server.get("rtc_mode") != os.environ["PI05_RTC_VERSION"]
    ):
        raise RuntimeError("当前模型服务与选择的权重或 RTC 不一致，请检查模型窗格")
    expected = os.environ.get("PI05_SLOT_CONTROL_HZ")
    if expected and server["training_config"] != "pi05_ur10e_yellow_cbr_full76_4000":
        if server.get("policy_control_hz", 30) != int(expected):
            raise RuntimeError("OpenPI 控制频率与选择的频率不一致")
        if expected == "60" and (
            server.get("native_action_hz") != 30 or server.get("prefix_frames") != 5
            or server.get("lead_ticks") != [9, 10] or server.get("execution_horizon") != 6
        ):
            raise RuntimeError("OpenPI 60 Hz 前缀或控制周期配置不一致")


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
        # Load the codec before accepting images or starting control. A cold OpenCV
        # import must not consume the bounded queue's entire capacity.
        self.segments = storage.Segments(self.trial.staging, self.trial.id, self.trial.schema["frames.csv"])
        self.trial.video_started = True
        self.encoder.start()
        self.reader.start()
        self.wait_next_pair(-1, timeout_sec=3)

    def check(self):
        if self.trial.journal.error:
            raise RuntimeError(f"录制日志故障 {self.trial.journal.error}")
        if self.error:
            raise RuntimeError(f"录制故障 {self.error}") from self.error

    def read(self):
        try:
            pair = self.camera.latest_pair()
            while not self.stop.is_set():
                receipt = time.monotonic_ns()
                try:
                    self.frames.put_nowait((pair, receipt))
                except queue.Full as exc:
                    raise RuntimeError("视频编码积压，帧队列已满") from exc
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
        segments = self.segments
        try:
            while True:
                try:
                    pair, receipt = self.frames.get(timeout=0.1)
                except queue.Empty:
                    if self.stop.is_set() and not self.reader.is_alive():
                        break
                    continue
                segments.append(pair, receipt)
            segments.commit()
        except Exception as exc:
            self.error = exc
            self.stop.set()
        finally:
            try:
                segments.finish()
            except Exception as exc:
                self.error = self.error or exc

    def close(self):
        self.stop.set()
        if self.reader.ident is not None:
            self.reader.join(timeout=2)
        if self.encoder.ident is not None:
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
        auto_audit=False,
        recording=None,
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
        if server.get("rtc_queue") == "AsyncRTCActionQueue":
            self.meta.update(
                policy_control_hz=30, recording_hz=30, rtc_queue=server["rtc_queue"],
                execution_horizon=server["execution_horizon"], checkpoint_file=server["checkpoint_file"],
                base_weights_sha256=server["base_weights_sha256"],
            )
        elif server.get("policy_control_hz") == 60:
            self.meta.update(
                policy_control_hz=60, recording_hz=30, inference_hz=server["inference_hz"],
                first_control_ticks=server["first_control_ticks"], checkpoint_file=server["checkpoint_file"],
            )
            for key in ("base_weights_sha256", "native_action_hz", "lead_ticks", "prefix_frames"):
                if key in server:
                    self.meta[key] = server[key]
        for key in ("gripper_feedback_adapter", "measured_hold_pos"):
            if key in server:
                self.meta[key] = server[key]
        if origin == "real":
            self.meta.update(asdict(recording or RecordingSession.start(server)))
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
        self.hard_press_open = False
        self.end_ns = None
        self.video_started = False
        self.journal = None
        self.auto_audit = auto_audit and origin == "real"
        self.lock = None
        if origin == "real":
            self.staging = self.folder / ".capture"
            self.lock = os.open(self.folder, os.O_RDONLY | os.O_DIRECTORY)
            try:
                fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.staging.mkdir()
                storage.sync_directory(self.folder)
                storage.sync_directory(self.folder.parent)
                self.journal = storage.Journal(self.staging, transform)
            except BaseException:
                os.close(self.lock)
                raise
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

        if self.journal:
            self.journal.put("event", self.events[-1])

    def toggle_hard_press(self):
        """Only record an edge. Control acknowledgements can arrive later than the key."""
        if self.hard_press_open:
            self._end_hard_press("key")
            return
        if self.held and not any(e["event_type"] == "correction_start" for e in self.events):
            print("接管暂停中，恢复控制后再按 I 标记硬摁。", flush=True)
            return
        self.event("hard_press_start", source="human" if self.held else "model")
        self.hard_press_open = True
        print(f"\n硬摁开始 · 相机帧 {self.live_frame} · 再按 I 结束这段", flush=True)

    def _end_hard_press(self, reason):
        if self.hard_press_open:
            self.event("hard_press_end", end_reason=reason)
            self.hard_press_open = False
            how = "结束" if reason == "key" else "自动收尾"
            print(f"\n硬摁{how} · 相机帧 {self.live_frame}", flush=True)

    def _press_intervals(self):
        """Resolve recorded key times against confirmed applied.csv rows, also on journal recovery."""
        times = [r["timestamp_ns"] for r in self.traces]
        first_human = next((i for i, row in enumerate(self.traces) if row["source"] == "human"), len(times))
        spans = []
        begin = None
        automatic = False
        for item in self.events:
            kind = item["event_type"]
            if kind not in ("hard_press_start", "hard_press_end"):
                continue
            frame = bisect_right(times, item["timestamp_ns"]) - 1
            # In the simulator the clock already points to the next tick while paused.
            if self.meta.get("data_origin") == "mujoco" and item.get("evidence_frame") is not None:
                frame = min(len(times) - 1, item["evidence_frame"])
            # The first manual command can share a timestamp with the hold acknowledgement.
            if item.get("end_reason") == "takeover":
                frame = first_human - 1
            elif item.get("end_reason") == "trial_end":
                frame = len(times) - 1
            elif kind == "hard_press_start" and item.get("source") == "human":
                frame = max(first_human, frame)
            item["control_frame"] = frame if 0 <= frame < len(times) else None
            if kind == "hard_press_start":
                begin = max(0, frame)
            elif begin is not None:
                if frame >= begin:
                    spans.append([begin, frame])
                    automatic |= item.get("end_reason") != "key"
                begin = None
        if begin is not None and begin < len(times):
            # A torn journal can lack its final edge. Recovery remains diagnostic only.
            spans.append([begin, len(times) - 1])
            automatic = True
        return spans, automatic

    def log_chunk(self, chunk):
        if self.journal:
            self.journal.put("chunk", [len(self.chunks) - 1, chunk.copy()])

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

        self.log_chunk(self.chunks[-1])

    def submitted(self, sequence):
        self.chunks[-1].update(chunk_id=sequence, status="submitted")
        self.log_chunk(self.chunks[-1])

    def ack(self, ack):
        kind = ack["kind"]
        if kind == "trace":
            if ack["command_id"] != len(self.traces) or ack["source"] not in ("human", "model"):
                self.fault = "missing or invalid controller sample"
            self.traces.append(ack)
            if self.journal:
                self.journal.put("trace", ack)
        elif kind == "closed":
            self.closed = ack["count"]
            self.event("controller_closed", dropped_tail=ack["dropped"])
        elif kind in ("started", "discarded"):
            for ci in reversed(range(len(self.chunks))):
                c = self.chunks[ci]
                if c["chunk_id"] == ack["seq"] and c["status"] == "submitted":
                    c.update(status=kind, actual_delay_frames=ack.get("offset"))
                    if "control_tick" in ack:
                        fields = (
                            "control_tick", "lead_ticks", "elapsed_ticks", "delay_overrun_ticks",
                            "backend_latency_ms", "servo_gain", "blend_ticks",
                        )
                        c.update({k: ack[k] for k in fields if k in ack})
                    if self.journal:
                        self.journal.put("chunk", [ci, c.copy()])
                    break
            else:
                self.fault = "unmatched controller plan"
        elif kind == "held":
            self._end_hard_press("takeover")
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
        self._end_hard_press("trial_end")
        self.event("end", reason=reason)
        try:
            if self.journal:
                try:
                    self.journal.close()
                except RuntimeError as exc:
                    error = error or str(exc)
                if self.video_started:
                    try:
                        storage.merge_segments(self.staging, self.folder)
                    except Exception as exc:
                        error = error or f"视频合并失败 {exc}"
            self.write_tables(reason, error)
            if self.journal and not self.outcome["control_error"]:
                # The durable outcome is the commit marker. Never remove parts before it.
                shutil.rmtree(self.staging, ignore_errors=True)
        finally:
            if self.lock is not None:
                os.close(self.lock)
                self.lock = None
            if self.auto_audit:
                schedule_audit(self.root)
        self.refresh_report()

    def write_tables(self, reason, error):
        spans, automatic = self._press_intervals()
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
                storage.flush(file)
        for name, lines in (("events.jsonl", self.events), ("chunks.jsonl", self.chunks)):
            with (self.folder / name).open("x") as file:
                for row in lines:
                    file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                storage.flush(file)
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
            "hard_press_intervals": spans,
            "hard_press_auto_closed": automatic,
        }
        write_json(self.folder / "outcome.json", self.outcome)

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
        label = "硬摁" if result.get("hard_press_intervals") else review_label(failure)
        # Keep the operator's observation even when a forced insertion ended inside the slot.
        reported_success = success
        if label == "硬摁":
            success = False
        result.update(
            reported_success=reported_success,
            review_label=label or None,
            autonomous_success=success and not assisted,
            assisted_success=success and assisted,
            corrections_approved=bool(assisted and approve),
            first_failure_code=None if label == "干净" else label or None,
            valid_for_comparison=True,
            reviewer=reviewer or self.meta["operator_id"],
        )
        write_json(self.folder / "outcome.json", result)
        dest = self.root / "reviewed" / self.id
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.folder.rename(dest)
        self.folder = dest
        storage.sync_directory(dest.parent)
        storage.sync_directory(self.root / "pending")
        storage.sync_directory(self.root)
        if self.auto_audit:
            schedule_audit(self.root)
        self.refresh_report()

    def prompt_review(self):
        print(
            f"\n回合 {self.id} 已保存到 {self.folder}，控制器回读 {self.outcome['recorded_steps']} 帧，人工 {self.outcome['human_steps']} 帧。"
        )
        if self.outcome["control_error"]:
            print("本轮只用于诊断", self.outcome["control_error"])
            return
        spans = self.outcome.get("hard_press_intervals", [])
        if spans:
            suffix = "（含自动收尾）" if self.outcome.get("hard_press_auto_closed") else ""
            print(f"硬摁区间{suffix} {spans}，控制帧从 0 起，含首尾。确认后本轮记为硬摁失败。")
        outcome = input("本轮最终结果 [y 成功 / n 失败 / 其他 待复核] ").strip().lower()
        if outcome not in ("y", "n"):
            return
        if spans:
            failure = "硬摁"
        else:
            print("硬摁一律记失败，碰沿按刚才的 y/n 判分。可输入编号、标签或自定义文字，回车跳过标签。")
            failure = input(f"回合标签 [{REVIEW_MENU}] ").strip()
        approve = False
        if self.outcome["interventions"] and self.outcome["human_steps"] < 50:
            print("本次人工段不足 50 帧，保留原始记录，不生成纠偏训练窗口。")
        elif self.outcome["interventions"]:
            print("人工段若有明显犹豫、反复试探或对不准，直接回车。会保留回合结果，不用这段动作训练。")
            approve = input("已复核整段人工纠偏，可作正例？[y/N] ").strip().lower() == "y"
        self.review(outcome == "y", approve=approve, failure=failure)
        label = self.outcome["review_label"] or "未标注"
        if self.outcome["autonomous_success"]:
            verdict = "自主成功"
        elif self.outcome["assisted_success"]:
            verdict = "辅助成功"
        else:
            verdict = "失败"
        print(f"已归档　{label} · {verdict}　{self.folder}")

    @classmethod
    def pending(cls, path):
        """Reopen the outcome of a finalized pending trial without contacting any device."""
        path = Path(path).resolve()
        if path.parent.name != "pending":
            raise ValueError("expected <root>/pending/<trial_id>")
        trial = cls.__new__(cls)
        trial.folder = path
        trial.auto_audit = False
        trial.root = path.parents[1]
        trial.id = path.name
        trial.meta = json.loads((path / "meta.json").read_text())
        trial.outcome = json.loads((path / "outcome.json").read_text())
        if (
            trial.meta["trial_id"] != trial.id
            or (trial.root / "reviewed" / trial.id).exists()
            or trial.meta.get("recovered")
        ):
            raise ValueError("invalid or already archived episode")
        if trial.outcome["valid_for_comparison"]:
            print("上次判分已写入，但归档中断。请重新确认结果。")
        return trial


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="复核已落盘的待确认回合。不会连接设备。")
    parser.add_argument("pending", type=Path)
    pending = Trial.pending(parser.parse_args().pending)
    pending.auto_audit = pending.meta.get("data_origin", "real") == "real"
    pending.prompt_review()
