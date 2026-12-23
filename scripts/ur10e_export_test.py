"""Offline regression tests for the UR10e capture-to-LeRobot boundary."""

import hashlib
import importlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import pytest

from examples.ur10e_yellow_block import prepare_rtc
from openpi.shared.ur10e_cameras import rgb224
from openpi.training import ur10e_export
from openpi.training.config import get_config


def test_vegetable_selection(monkeypatch):
    directory = Path(__file__).resolve().parents[1] / "examples" / "ur10e_vegetable"
    monkeypatch.syspath_prepend(str(directory))
    # The command-line scripts also import their local helpers from this directory.
    prepare_all157 = importlib.import_module("prepare_all157")
    prepare_stage1 = importlib.import_module("prepare_stage1")

    manifest = json.loads((directory / "episode_manifest.json").read_text())
    stage1 = prepare_stage1.training_manifest(manifest)
    all157 = prepare_all157.training_manifest(manifest)
    assert len(stage1["episodes"]) == 50
    assert {e["scene_group"] for e in stage1["episodes"]} == {0, 1, 2}
    assert len(all157["episodes"]) == 157
    assert {e["stage"] for e in all157["episodes"]} == {1, 2, 3}
    for selected in (stage1, all157):
        assert selected["horizon"] == 50
        assert {e["split"] for e in selected["episodes"]} == {"train"}


def test_yellow_eligibility_and_historical_split(tmp_path):
    cfg = get_config(prepare_rtc.CONFIG_NAME)
    names = [f"episode_{i:03d}" for i in range(76)]
    for name in [*reversed(names), "episode_invalid"]:
        episode = tmp_path / name
        episode.mkdir()
        (episode / "READY").touch()
        metadata = {
            "task": prepare_rtc.CAPTURE_TASK,
            "object": prepare_rtc.CAPTURE_OBJECT,
            "outcome": "success",
            "num_frames": 60,
            "capture_fps": 30,
            "eligible_for_training_export": True,
        }
        (episode / "metadata.json").write_text(json.dumps(metadata))
        (episode / "validation.json").write_text(json.dumps({"valid": name in names, "num_frames": 60}))
    manifest = prepare_rtc.build_manifest(tmp_path, cfg)
    assert set(manifest["skipped"]) == {"episode_invalid"}
    assert manifest["task"] == cfg.data.default_prompt
    held_out = random.Random(42).sample(names, 24)
    groups = {s: {e["episode"] for e in manifest["episodes"] if e["split"] == s} for s in ("train", "val", "test")}
    assert groups["val"] == set(held_out[:12])
    assert groups["test"] == set(held_out[12:])
    assert groups["train"] == set(names) - set(held_out)

    (tmp_path / names[0] / "validation.json").write_text('{"valid": false}')
    with pytest.raises(ValueError, match="found 75"):
        prepare_rtc.build_manifest(tmp_path, cfg)


def test_export_checks_frames_and_preserves_window_metadata(tmp_path):
    directory = tmp_path / "episode_0"
    directory.mkdir()
    (directory / "READY").touch()
    (directory / "metadata.json").write_text('{"task":"place_in_basket","object":"vegetable","outcome":"success"}')
    frame = directory / "sample.png"
    Image.new("RGB", (640, 480), "red").save(frame)
    camera = {"path": frame.name, "sha256": hashlib.sha256(frame.read_bytes()).hexdigest()}
    telemetry = {
        "actual_tcp_pose_rotvec": [0.0] * 6,
        "gripper_actual_open_positive": 1.0,
        "control.observed_action": {"action": [0.0] * 7},
    }
    row = {"opst_cam": camera, "wrist_cam": camera, "telemetry": telemetry}
    (directory / "records.jsonl").write_text((json.dumps(row) + "\n") * 3)
    entry = {
        "episode": "episode_0",
        "split": "train",
        "stage": 1,
        "scene_group": 2,
        "n": 3,
        "start": 0,
        "stop": 3,
        "gaps": [],
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"fps": 30, "horizon": 2, "task": "demo", "episodes": [entry]}))
    out = tmp_path / "export"
    ur10e_export.export_splits(
        tmp_path,
        out,
        manifest,
        splits=("train",),
        capture_task="place_in_basket",
        capture_object="vegetable",
        task_prompt="demo",
        grouped=True,
    )
    assert (out / "COMPLETE").is_file()
    assert pq.ParquetFile(out / "train/data/chunk-000/episode_000000.parquet").metadata.num_rows == 3
    (window,) = json.loads((out / "train/meta/full_windows.json").read_text())
    assert window["valid_starts"] == 2
    assert window["scene_group"] == 2
    assert window["stage"] == 1
    with Image.open(frame) as img:
        pixels = rgb224(img)
    assert not np.any(pixels[:28])
    assert np.all(pixels[28:196, :, 0] == 255)
    camera["sha256"] = "bad digest"
    with pytest.raises(ValueError, match="Frame digest mismatch"):
        ur10e_export.encode_pair((directory, row))
