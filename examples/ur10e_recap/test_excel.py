"""Exercise actual save/review hooks and read the workbook as Excel XML. No hardware needed."""

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from zipfile import ZipFile

from ur_capture import recap_excel
from ur_capture.recap_labels import RecordingSession
from ur_capture.recap_record import Trial


def read_book(path, numbers=(1, 2, 3)):
    with ZipFile(path) as book:
        assert book.testzip() is None
        sheets = []
        for n in numbers:
            sheet = ET.fromstring(book.read(f"xl/worksheets/sheet{n}.xml"))
            values = {}
            for cell in sheet.findall(".//{*}c"):
                ref = cell.get("r")
                if cell.get("t") == "inlineStr":
                    values[ref] = cell.findtext("{*}is/{*}t")
                    assert cell.find("{*}f") is None
                else:
                    value = cell.findtext("{*}v")
                    values[ref] = float(value) if value and cell.get("t") != "str" else value
            sheets.append(values)
        return sheets


class TestExcel(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "测试 数据"
        self.file = self.root / "RECAP实验记录.xlsx"

    def record(self, human=0, *, split="train", digest="a", origin="real", fault=None, recording=None):
        server = {
            "training_config": "v4_mix",
            "checkpoint_dir": "/weights/mix/4000",
            "model_sha256": digest * 64,
            "norm_stats_sha256": "d" * 64,
            "rtc_mode": "v2",
            "rtc_denoise_steps": 10,
        }
        trial = Trial(
            self.root,
            "S01",
            split,
            server,
            "task",
            [0] * 6,
            list,
            20,
            900,
            operator="test",
            recording=recording,
            origin=origin,
            clock=iter([10**9, 10**9, 4 * 10**9, 4 * 10**9, 4 * 10**9]).__next__,
        )
        trial.chunks = [{"chunk_id": 1, "status": "started", "active_ns": None}]
        for i in range(50 + human):
            trial.traces.append(
                {
                    "command_id": i,
                    "source": "human" if i >= 50 else "model",
                    "timestamp_ns": 10**9 + i * 30_000_000,
                    "observation_ns": 10**9,
                    "state": [0] * 7,
                    "applied": [0] * 7,
                    "session": "fixture",
                    "chunk_id": 1,
                    "action_index": i,
                    "feedback_ns": 10**9,
                }
            )
        trial.closed = len(trial.traces)
        (trial.folder / "base.mp4").touch()
        trial.save("stop", error=fault)
        return trial

    def test_slot_review_choices_and_workbook(self):
        cases = [
            ("n", "1", "空抓", False),
            ("y", "2", "干净", True),
            ("y", "碰沿", "碰沿", True),
            ("n", "3", "碰沿", False),
            ("y", "4", "硬摁", False),
            ("n", "硬摁", "硬摁", False),
            ("y", " 硬按 ", "硬摁", False),
            ("y", "硬是按进去的", "硬摁", False),
            ("n", "抓偏", "抓偏", False),
            ("y", "", None, True),
        ]
        expected = {}
        for answer, label, tag, passed in cases:
            trial = self.record()
            with patch("builtins.input", side_effect=[answer, label]), patch("builtins.print"):
                trial.prompt_review()
            saved = json.loads((trial.folder / "outcome.json").read_text())
            self.assertEqual(trial.folder.parent.name, "reviewed")
            self.assertEqual(saved["review_label"], tag)
            self.assertEqual(saved["first_failure_code"], None if tag == "干净" else tag)
            self.assertIs(saved["reported_success"], answer == "y")
            self.assertIs(saved["autonomous_success"], passed)
            self.assertFalse(saved["assisted_success"])
            expected[trial.id] = (tag, "是" if passed else "否")
        detail, models, stock = read_book(self.file)
        self.assertEqual(detail["I1"], "回合标签")
        self.assertEqual(stock["A10"], "回合标签")
        for i in range(2, len(cases) + 2):
            self.assertEqual((detail[f"I{i}"], detail[f"F{i}"]), expected[detail[f"S{i}"]])
        self.assertEqual(models["C5"], 3)
        failed = {stock[f"A{i}"]: stock[f"F{i}"] for i in range(11, 16)}
        self.assertEqual(failed, {"硬摁": 4, "碰沿": 1, "干净": 0, "抓偏": 1, "空抓": 1})

    def test_assisted_and_pending_labels(self):
        pressed = self.record(50)
        pressed.review(success=True, failure="硬摁")
        self.assertFalse(pressed.outcome["assisted_success"])
        self.assertFalse(pressed.outcome["autonomous_success"])
        touched = self.record(50)
        touched.review(success=True, failure="碰沿", approve=True)
        self.assertTrue(touched.outcome["assisted_success"])
        self.assertFalse(touched.outcome["autonomous_success"])
        self.assertTrue(touched.outcome["corrections_approved"])
        trial = self.record()
        with patch("builtins.input", return_value=""), patch("builtins.print"):
            trial.prompt_review()
        self.assertEqual(trial.folder.parent.name, "pending")
        self.assertFalse(trial.outcome["valid_for_comparison"])

    def test_old_labels_are_not_rejudged(self):
        trial = self.record()
        trial.review(success=True)
        path = trial.folder / "outcome.json"
        legacy = json.loads(path.read_text())
        legacy.pop("review_label")
        legacy.pop("reported_success")
        legacy["first_failure_code"] = "硬是按进去的"
        path.write_text(json.dumps(legacy))
        detail, _, _ = read_book(recap_excel.rebuild(self.root))
        self.assertEqual(detail["I2"], "硬是按进去的")
        self.assertEqual(detail["F2"], "是")
        self.assertEqual(json.loads(path.read_text()), legacy)

    def test_session_labels_survive_review_and_separate_identical_names(self):
        server = {"training_config": "pi05_ur10e_yellow_v4_mix", "checkpoint_dir": "/weights/mix/4000"}
        first = RecordingSession.start(server, name="第一组", weight="=Mix 4k")
        second = RecordingSession.start(server, name="第一组", weight="=Mix 4k")
        assert first.test_session_id != second.test_session_id
        trial = self.record(recording=first)
        meta = Trial.pending(trial.folder).meta
        assert meta["test_session_id"] == first.test_session_id
        assert meta["session_name"] == "第一组"
        assert meta["session_id"] == "fixture"
        assert meta["weight_name"] == "=Mix 4k"
        assert meta["checkpoint_name"] == "v4/mix/4000"
        Trial.pending(trial.folder).review(success=True)
        self.record(recording=first).review(success=False, failure="抓偏")
        self.record(recording=first, digest="b").review(success=True)
        self.record(recording=second)
        self.record(recording=second, human=50).review(success=True, approve=True)
        detail, models, sessions = read_book(self.file, (1, 2, 4))
        assert detail["Z2"] == "第一组"
        assert detail["AB2"] == "v4/mix/4000"
        assert detail["AC2"] == "fixture"
        assert detail["B2"].startswith("=Mix 4k")
        assert sorted([models["B5"], models["B6"]]) == [1, 3]
        index = {(sessions[f"L{i}"], sessions[f"M{i}"]): i for i in range(5, 8)}
        i = index[first.test_session_id, "a" * 64]
        assert [sessions[f"{k}{i}"] for k in "CDE"] == [2, 1, 0.5]
        assert sessions["E" + str(index[first.test_session_id, "b" * 64])] == 1
        j = index[second.test_session_id, "a" * 64]
        assert [sessions[f"{k}{j}"] for k in "CEFIJ"] == [1, 0, 1, 1, 1]
        with ZipFile(self.file) as book:
            sheet = ET.fromstring(book.read("xl/worksheets/sheet4.xml"))
            formula = sheet.findtext(f".//{{*}}c[@r='C{i}']/{{*}}f")
            assert f"$AA$2:$AA$6=$L{i}" in formula
            assert f"$X$2:$X$6=$M{i}" in formula
            assert sheet.find("{*}autoFilter").get("ref") == "A4:M7"

    def test_legacy_trial_has_no_invented_session(self):
        trial = self.record()
        trial.review(success=True)
        path = trial.folder / "meta.json"
        meta = json.loads(path.read_text())
        for key in ("weight_name", "checkpoint_name", "test_session_id", "session_name"):
            meta.pop(key)
        path.write_text(json.dumps(meta))
        details, models, sessions = read_book(recap_excel.rebuild(self.root), (1, 2, 4))
        assert details["Z2"] == "历史未标记"
        assert details["AA2"] is None
        assert details["AC2"] == "fixture"
        assert details["B2"] == "mix/4000"
        assert models["B5"] == 1
        assert "A5" not in sessions
        assert json.loads(path.read_text()) == meta

    def test_review_replaces_pending_row_and_links(self):
        trial = self.record()
        details, models, stock = read_book(self.file)
        assert details["E2"] == "待复核"
        assert details["L2"] == 3
        assert details["S2"] == trial.id
        assert details["F2"] is None
        assert models["B5"] == 0
        assert not models["D5"]
        assert stock["F7"] == 1
        subprocess.run(
            [sys.executable, str(recap_excel.TEMPLATE.with_name("recap_record.py")), str(trial.folder)],
            input="y\n\n",
            text=True,
            check=True,
            capture_output=True,
        )
        details, models, stock = read_book(self.file)
        assert details["F2"] == "是"
        assert details["E2"] == "已复核"
        assert "S3" not in details
        assert models["D5"] == 1
        assert not models["H5"]
        assert stock["F7"] == 0
        with ZipFile(self.file) as book:
            links = ET.fromstring(book.read("xl/worksheets/_rels/sheet1.xml.rels"))
            assert [link.get("Target") for link in links] == [f"reviewed/{trial.id}/base.mp4", f"reviewed/{trial.id}/"]
            xml = ET.fromstring(book.read("xl/worksheets/sheet2.xml"))
            assert "B5=0" in xml.findtext(".//{*}c[@r='D5']/{*}f")
        self.file.unlink()
        assert read_book(recap_excel.rebuild(self.root)) == [details, models, stock]

    def test_denominators_inventory_and_isolation(self):
        self.record().review(success=True)
        self.record(50).review(success=True, approve=True, failure="抓偏")
        self.record(50, split="val").review(success=False, approve=True, failure="抓偏")
        self.record().review(success=False, failure="=1+2")
        self.record(fault="controller lost")
        self.record()
        self.record(digest="b").review(success=True)
        self.record(50, origin="mujoco").review(success=True, approve=True)
        details, models, stock = read_book(recap_excel.rebuild(self.root))
        row = 5 if models["K5"] == "a" * 64 else 6
        assert [models[f"{col}{row}"] for col in "BCDEFGHIJ"] == [4, 1, 0.25, 2, 0.5, 1, 0.5, 1, 1]
        assert "K6" in models
        assert "K7" not in models
        assert [stock[col + "7"] for col in "BCDEFGHIJ"] == [5, 2, 1, 2, 1, 1, 2, 1, 50]
        assert stock["A11"] == "抓偏"
        assert stock["B11"] == 2
        assert stock["F11"] == 1
        assert stock["A12"] == "=1+2"
        assert stock["F12"] == 1
        assert "S8" in details
        assert "S9" not in details
        _, sim, sim_stock = read_book(self.root / "MuJoCo演练记录.xlsx")
        assert sim["B5"] == 1
        assert sim_stock["I7"] == 0

    def test_failed_refresh_keeps_raw_data_and_previous_book(self):
        first = self.record()
        old = self.file.read_bytes()
        errors = io.StringIO()
        with patch.object(recap_excel, "write_workbook", side_effect=OSError("disk full")), redirect_stderr(errors):
            first.review(success=True)
        assert "Excel 更新失败" in errors.getvalue()
        assert json.loads((first.folder / "outcome.json").read_text())["autonomous_success"]
        assert self.file.read_bytes() == old
        assert not list(self.root.glob(".recap-*"))
        self.record()
        assert read_book(self.file)[1]["D5"] == 1
