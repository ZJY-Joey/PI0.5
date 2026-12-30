"""Failure injection in disposable child processes. No ROS, physical camera, or robot."""

import csv
import hashlib
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np
from ur_capture import recap_excel
from ur_capture import recap_record as recorder
from ur_capture import recap_recovery
from ur_capture import recap_storage as storage

from openpi.training.recap import PROMPT
from openpi.training.recap import audit
from openpi.training.recap import prepare
from openpi.training.recap import read_json


class Camera:
    def latest_pair(self, index=0):
        image = np.full((96, 128, 3), 15 + index % 200, np.uint8)
        frame = SimpleNamespace(bgr=image, capture_monotonic_ns=time.monotonic_ns())
        return SimpleNamespace(opst_frame=frame, wrist_frame=frame, pair_sequence=index)

    def wait_next_pair(self, last, timeout_sec):
        time.sleep(0.023)
        return self.latest_pair(last + 1)


def trial_at(root, *, auto=False):
    meta = {
        "training_config": "mix",
        "checkpoint_dir": "mix/4000",
        "model_sha256": "a" * 64,
        "norm_stats_sha256": "b" * 64,
        "rtc_mode": "v2",
        "rtc_denoise_steps": 10,
    }
    return recorder.Trial(
        root,
        "S01",
        "train",
        meta,
        PROMPT,
        np.zeros(6),
        lambda value: np.array(value) + 0.1,
        20,
        900,
        operator="offline",
        auto_audit=auto,
    )


def trace(trial, i):
    now = time.monotonic_ns()
    if i % 20 == 0:
        trial.prediction({"state": np.zeros(7)}, now / 1e9, now, np.ones((50, 7)), now + 1)
        trial.submitted(i // 20 + 1)
        trial.ack({"kind": "started", "seq": i // 20 + 1})
    trial.ack(
        {
            "kind": "trace",
            "command_id": i,
            "source": "model",
            "session": "test",
            "timestamp_ns": now,
            "observation_ns": now - 50,
            "feedback_ns": now + 100,
            "state": [0.1] * 7,
            "applied": [0.2] * 7,
            "chunk_id": i // 20 + 1,
            "action_index": i % 20,
        }
    )


def run_child(root, mode):
    trial = trial_at(root, auto=mode == "review")
    feed = recorder.PairFeed(Camera(), trial)
    reason = "interrupted"
    with recorder.CaptureSignals() as signals:
        try:
            feed.start()
            for i in range(70 if mode in ("kill", "review") else 5):
                signals.check()
                feed.check()
                trace(trial, i)
                time.sleep(1 / 30)
            if mode == "review":
                trial.ack({"kind": "closed", "count": 70, "dropped": 0})
                reason = "stopped"
            else:
                (root / "ready").write_text(trial.id)
                for _ in range(2000):
                    signals.check()
                    time.sleep(0.01)
                raise TimeoutError("parent did not send signal")
        except KeyboardInterrupt:
            pass
        finally:
            feed.close()
            trial.save(reason, error=signals.received)
    if mode == "review":
        trial.review(success=True)


def decode(path):
    with av.open(str(path)) as container:
        return [frame.to_ndarray(format="rgb24").mean() for frame in container.decode(video=0)]


def wait_for(predicate, deadline=15):
    end = time.monotonic() + deadline
    while not predicate():
        if time.monotonic() > end:
            raise TimeoutError("waiting for independent capture/audit process")
        time.sleep(0.05)


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "采集 records"
        (self.root / "reviewed").mkdir(parents=True)

    def child(self, mode):
        process = subprocess.Popen(
            [sys.executable, __file__, "--probe", str(self.root), mode],
            env={**os.environ, "PI05_AUDIT_PYTHON": sys.executable},
        )
        self.addCleanup(self.stop_child, process)
        return process

    @staticmethod
    def stop_child(process):
        if process.poll() is None:
            process.kill()
            process.wait(timeout=5)

    def test_sigkill_preserves_sealed_prefix(self):
        child = self.child("kill")
        marker = self.root / "ready"
        wait_for(marker.exists)
        trial_id = marker.read_text()
        folder = self.root / "pending" / trial_id
        stage = folder / ".capture"
        wait_for((stage / "000000").is_dir)
        assert "跳过" in recap_recovery.recover(self.root)[trial_id]
        assert not audit.incremental(self.root)["pending_failed"]
        child.kill()
        assert child.wait(timeout=10) == -signal.SIGKILL
        journal = stage / "journal.jsonl"
        with journal.open("ab") as file:
            file.write(b'["trace", {"t":')  # power loss during a write
        before = hashlib.sha256(journal.read_bytes()).hexdigest()
        recap_recovery.recover(self.root)
        copy = folder / "recovered"
        status = read_json(copy / "status.json")
        assert status["confirmed_actions"] > 0
        assert status["video_pairs"] >= 60
        assert "末行" in status["journal"]
        for camera in ("base", "wrist"):
            assert len(decode(copy / f"{camera}.mp4")) == status["video_pairs"]
        with (copy / "applied.csv").open() as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == status["confirmed_actions"]
        assert abs(float(rows[0]["target_x_m"]) - 0.3) < 1e-5
        assert (copy / "chunks.jsonl").stat().st_size > 0
        assert (copy / "events.jsonl").stat().st_size > 0
        restored = read_json(copy / "meta.json")
        assert not restored["train_allowed"]
        original = read_json(folder / "meta.json")
        for key in ("test_session_id", "session_name", "weight_name", "checkpoint_name"):
            assert restored[key] == original[key]
            assert restored[key]
        assert not read_json(copy / "outcome.json")["valid_for_comparison"]
        assert not (folder / "outcome.json").exists()
        report = audit.incremental(self.root)
        assert "仅诊断" in report["pending_failed"][trial_id]
        assert not report["reviewed"]
        assert recap_excel.collect(self.root, "real")[0]["E"] == "异常"
        assert "已有" in recap_recovery.recover(self.root)[trial_id]
        assert before == hashlib.sha256(journal.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, "excluded"):  # noqa: PT027
            prepare.convert(copy, self.root, 80)

    def test_catchable_signals(self):
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            child = self.child("signal")
            marker = self.root / "ready"
            wait_for(marker.exists)
            folder = self.root / "pending" / marker.read_text()
            marker.unlink()
            child.send_signal(sig)
            assert child.wait(timeout=10) == 0
            outcome = read_json(folder / "outcome.json")
            assert outcome["control_error"] == sig.name
            assert not outcome["valid_for_comparison"]
            assert outcome["recorded_steps"] == 5
            assert len(decode(folder / "base.mp4")) > 0
            assert not (folder / "recovered").exists()

    def test_detached_review_audit_and_merge(self):
        child = self.child("review")
        assert child.wait(timeout=20) == 0
        folder = next((self.root / "reviewed").iterdir())
        report = self.root / "audit/latest.json"
        wait_for(lambda: report.exists() and bool(read_json(report)["reviewed"]))
        assert read_json(report)["reviewed"][0]["name"] == folder.name
        assert not (folder / ".capture").exists()
        with (folder / "frames.csv").open() as file:
            rows = list(csv.DictReader(file))
        for camera in ("base", "wrist"):
            values = decode(folder / f"{camera}.mp4")
            assert len(values) > 60
            assert [int(r["video_index"]) for r in rows if r["camera_id"] == camera] == list(range(len(values)))
            assert max(abs(val - i - 15) for i, val in enumerate(values)) < 9
        wait_for((self.root / "audit/latest.txt").exists)

    def test_damaged_segment_and_missing_outcome(self):
        trial = trial_at(self.root)
        parts = storage.Segments(trial.staging, trial.id, trial.schema["frames.csv"])
        for i in range(4):
            parts.append(Camera().latest_pair(i), time.monotonic_ns())
            if i % 2:
                parts.commit()
        parts.finish()
        (trial.staging / "000001/wrist.mp4").write_bytes(b"truncated")
        trial.journal.close()
        os.close(trial.lock)
        recap_recovery.recover(self.root)
        assert read_json(trial.folder / "recovered/status.json")["video_pairs"] == 2
        assert (trial.staging / "000001/wrist.mp4").read_bytes() == b"truncated"

    def test_encoder_continues_during_slow_sync(self):
        stalled = threading.Event()
        resume = threading.Event()
        sync = storage.sync_segment

        def slow_sync(part):
            stalled.set()
            if not resume.wait(8):
                raise TimeoutError("video encoding stalled on disk flush")
            sync(part)

        trial = trial_at(self.root)
        feed = recorder.PairFeed(Camera(), trial)
        with patch.object(storage, "sync_segment", slow_sync), patch.object(storage, "SEGMENT_FRAMES", 30):
            feed.start()
            try:
                wait_for(stalled.is_set, deadline=5)
                wait_for(lambda: feed.segments.total >= 74, deadline=5)
                feed.check()
            finally:
                resume.set()
                feed.close()
        # Check the fallback on a capture host where only OpenCV is installed.
        with patch.dict(sys.modules, {"av": None}):
            trial.save("interrupted")
        assert len(decode(trial.folder / "base.mp4")) >= 74

    def test_journal_io_failure(self):
        trial = trial_at(self.root)
        with patch.object(storage, "flush", side_effect=OSError("disk full")):
            trace(trial, 0)
            with self.assertRaisesRegex(RuntimeError, "disk full"):  # noqa: PT027
                trial.journal.close()
        trial.save("interrupted")
        assert trial.outcome["control_error"]
        assert not trial.outcome["valid_for_comparison"]
        assert trial.staging.is_dir()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--probe":
        run_child(Path(sys.argv[2]), sys.argv[3])
    else:
        unittest.main()
