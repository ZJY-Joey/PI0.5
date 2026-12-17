"""Independently verify rollout synchronization and RTC execution against disk artifacts."""

import argparse
import json
from pathlib import Path

import av
import numpy as np


def read_rows(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def verify(folder):
    meta = json.loads((folder / "metadata.json").read_text())
    summary = json.loads((folder / "summary.json").read_text())
    records = read_rows(folder / "records.jsonl")
    events = read_rows(folder / "chunks.jsonl")
    n = len(records)
    assert n > 0 and summary["executed_steps"] == n
    assert summary["observation_frames"] == n + 1
    with np.load(folder / "trajectory.npz") as data:
        for key in ("image", "wrist_image"):
            rgb = data[key]
            assert rgb.shape == (n + 1, 168, 224, 3) and rgb.dtype == np.uint8
            assert rgb.max() > rgb.min()
        assert data["state"].shape == (n + 1, 7)
        assert data["actions"].shape == data["requested_actions"].shape == (n, 7)
        for key in ("state", "actions", "requested_actions"):
            assert np.isfinite(data[key]).all()
        np.testing.assert_allclose(data["state"][:-1], [r["state"] for r in records])
        np.testing.assert_allclose(data["state"][1:], [r["next_state"] for r in records])
        np.testing.assert_allclose(data["actions"], [r["applied_action"] for r in records])
        np.testing.assert_allclose(data["requested_actions"], [r["requested_action"] for r in records])
    previous_end = 0.0
    for i, row in enumerate(records):
        assert (row["frame"], row["next_frame"]) == (i, i + 1)
        assert np.isclose(row["sim_time_s"], previous_end)
        previous_end = row["next_sim_time_s"]
        assert np.isclose(previous_end, (i + 1) / meta["fps"], atol=0.0006)
    with av.open(str(folder / "preview.mp4")) as clip:
        assert sum(1 for _ in clip.decode(video=0)) == n + 1
    assert summary["reward"] == int(summary["success"])
    assert summary["terminated"] != summary["truncated"]
    assert (summary["stable_in_target_s"] >= 0.25) if summary["success"] else summary["reward"] == 0

    predictions = {e["chunk_id"]: e for e in events if e["event"] == "prediction"}
    handoffs = [e for e in events if e["event"] == "handoff" and e["frame"] < n]
    if meta["action_source"] == "policy":
        assert predictions and handoffs
        for row in records:
            pred = predictions[row["chunk_id"]]
            index = row["frame"] - pred["request_frame"]
            assert row["action_index"] == index >= pred["prefix_delay"]
            np.testing.assert_allclose(row["requested_action"], pred["actions"][index])
        for event in handoffs:
            pred = predictions[event["chunk_id"]]
            tick = event["frame"]
            start = pred["request_frame"]
            assert tick - start == pred["prefix_delay"] == event["d_est"] == event["d_actual"]
            assert records[tick]["chunk_id"] == pred["chunk_id"]
            if start < tick:
                assert all(row["chunk_id"] != event["chunk_id"] for row in records[start:tick])
                np.testing.assert_allclose(pred["prefix_actions"], [r["requested_action"] for r in records[start:tick]])
                np.testing.assert_allclose(pred["actions"][:tick - start], pred["prefix_actions"], atol=1e-5)
    return {"verified": True, "source": meta["action_source"], "steps": n,
            "frames_per_camera": n + 1, "predictions": len(predictions),
            "rtc_handoffs": len(handoffs), "terminal_reason": summary["terminal_reason"], "reward": summary["reward"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(verify(parser.parse_args().folder), indent=2))
