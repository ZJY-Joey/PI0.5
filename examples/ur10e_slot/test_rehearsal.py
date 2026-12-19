"""No robot or model service. Run with the V4 simulator environment and EGL."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

import av
import numpy as np
from rehearse import Exercise

from openpi.training.recap import prepare


def drain(lab):
    for _ in range(901):
        if lab.mode not in ("moving", "auto"):
            return
        lab.step()
    raise AssertionError("unbounded playback")


def branch(lab):
    lab.command("start", {})
    drain(lab)
    assert lab.tick == 80
    assert lab.mode == "paused"
    assert lab.snapshot()["err"] == 24.49
    lab.command("flag", {})
    lab.command("take", {})
    assert lab.mode == "held"
    lab.command("arm", {"grip": 100 if lab.snapshot()["grip_closed"] else 0})


class ExerciseTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.lab = Exercise(self.root)
        self.addCleanup(self.lab.resources.close)

    def test_binary_handoff(self):
        lab = self.lab
        lab.command("start", {})
        drain(lab)
        lab.command("take", {})
        lab.cell.data.ctrl[6] = 245
        assert lab.snapshot()["grip_closed"]
        with self.assertRaisesRegex(ValueError, "开关状态"):  # noqa: PT027
            lab.command("arm", {"grip": 0})
        assert lab.mode == "held"
        lab.command("arm", {"grip": 64})
        assert lab.mode == "manual"
        assert lab.cell.data.ctrl[6] == 245
        lab.command("stop", {})

    def test_operator(self):
        lab = self.lab
        branch(lab)
        for cmd in ("x+", "ccw", "hold", "hold"):
            lab.command(cmd, {})
            drain(lab)
        assert lab.snapshot()["err"] < 24.49
        lab.command("stop", {})
        lab.command("review", {"success": False, "approve": True, "failure": "test"})
        assert lab.log.outcome["corrections_approved"]
        assert not lab.log.outcome["autonomous_success"]
        assert lab.log.outcome["human_steps"] >= 50
        assert not lab.log.outcome["expert_steps"]
        folder = lab.log.folder
        meta = json.loads((folder / "meta.json").read_text())
        assert meta["data_origin"] == "mujoco"
        assert not meta["train_allowed"]
        with self.assertRaisesRegex(ValueError, "excluded"):  # noqa: PT027
            prepare.convert(folder, self.root, 80)
        with (folder / "applied.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == lab.tick
        assert [r["source"] for r in rows] == ["model"] * 80 + ["human"] * (lab.tick - 80)
        stamps = prepare.timestamps(rows, "timestamp_ns")
        assert np.max(abs(np.diff(stamps) - 1e9 / 30)) < 1
        for camera in ("base", "wrist"):
            frames = prepare.table(folder / "frames.csv", lab.log.id)
            images = np.empty((lab.tick, 168, 224, 3), np.uint8)
            prepare.camera(folder, frames, camera, stamps, 80, images)
            assert np.std(images) > 5
            with av.open(str(folder / f"{camera}.mp4")) as f:
                assert f.streams.video[0].frames == lab.tick

    def test_guided(self):
        lab = self.lab
        branch(lab)
        lab.command("x+", {})
        drain(lab)
        lab.command("guide", {})
        drain(lab)
        assert lab.mode == "review"
        assert lab.success()
        lab.command("review", {"success": True, "approve": True})
        assert lab.log.outcome["assisted_success"]
        assert not lab.log.outcome["autonomous_success"]
        assert not lab.log.outcome["corrections_approved"]
        assert lab.expert_steps > 50
        assert lab.log.outcome["first_failure_frame"] == 79
        lab.command("reset", {})
        assert lab.tick == 0
        assert lab.mode == "ready"

    def test_no_takeover(self):
        lab = self.lab
        lab.command("case", {"code": "M8"})
        lab.command("start", {})
        drain(lab)
        assert lab.success()
        lab.command("review", {"success": True})
        assert lab.log.outcome["autonomous_success"]
        assert not lab.log.outcome["interventions"]


if __name__ == "__main__":
    unittest.main()
