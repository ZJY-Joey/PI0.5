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
from ur_capture.recap_record import Trial


def read_book(path):
    with ZipFile(path) as book:
        assert book.testzip() is None
        sheets = []
        for n in (1, 2, 3):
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

    def record(self, human=0, *, split="train", digest="a", origin="real", fault=None):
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
