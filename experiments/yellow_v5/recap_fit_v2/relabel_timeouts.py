"""Drop autonomous timeout terminal samples, recalibrating from frozen scores without fitting a model."""

import argparse
import json
from pathlib import Path
import shutil

from audit_advantages import audit
from openpi.training.recap import new_directory
from openpi.training.recap import read_json
from openpi.training.recap import require
from openpi.training.recap import sha256
from openpi.training.recap import value


def save(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False, default=int) + "\n")


def relabel(base, step, output, publish_as=None, source=None):
    if source is None:
        source = base / "labels" / str(step)
    original = read_json(source / "ready.json")
    report = read_json(source / "report.json")
    require(
        original["step"] == step
        and report.get("label_rule") in (None, "autonomous_timeout_end_negative_v1")
        and report["manual_windows"] == 0
        and report["horizon"] == 50,
        "expected complete pre-exclusion autonomous labels",
    )
    require(sha256(source / "report.json") == original["report_sha256"], "source report changed")
    for key, file in (
        ("manifest", "manifest.json"),
        ("windows", "windows.jsonl"),
        ("predictions", "predictions.npz"),
        ("value", "value.pt"),
    ):
        require(sha256(source / file) == report[key + "_sha256"], f"source checksum changed for {file}")
    rows = read_json(source / "manifest.json")
    with (source / "windows.jsonl").open() as stream:
        windows = [json.loads(line) for line in stream]
    windows, stats = value.label_windows(rows, windows, quantile=report["quantile"])
    timeouts = {
        r["name"]: r["length"] - report["horizon"]
        for r in rows
        if r["split"] == "train" and r["terminal_reason"] == "timeout" and not r["success"]
    }
    require(stats["timeout_windows_dropped"] == len(timeouts), "missing timeout window")
    require(
        stats["autonomous_windows"] + len(timeouts) == report["autonomous_windows"],
        "unexpected window loss",
    )
    for data in (original, report):
        data.pop("timeout_windows", None)
        data.pop("timeout_overrides", None)
    with new_directory(output) as tmp:
        for file in ("value.pt", "predictions.npz", "manifest.json"):
            shutil.copyfile(source / file, tmp / file)
        changed = dropped = 0
        kept = iter(windows)
        with (source / "windows.jsonl").open() as src, (tmp / "windows.jsonl").open("w") as dest:
            for line in src:
                old = json.loads(line)
                if old["start"] == timeouts.get(old["name"]):
                    dropped += 1
                    continue
                window = next(kept)
                if old == window:
                    dest.write(line)
                    continue
                require(
                    window == {**old, "positive": old["advantage"] > stats["threshold"]},
                    "unexpected window change",
                )
                changed += 1
                dest.write(json.dumps(window, allow_nan=False) + "\n")
        require(next(kept, None) is None and dropped == len(timeouts), "wrong number of retained windows")
        del kept, windows
        save(
            tmp / "report.json",
            {
                **report,
                **stats,
                "windows_sha256": sha256(tmp / "windows.jsonl"),
                "before_drop_report_sha256": original["report_sha256"],
                "before_drop_windows_sha256": report["windows_sha256"],
                "before_drop_threshold": report["threshold"],
                "retained_labels_changed": changed,
            },
        )
        ready = {
            **original,
            "RECAP_LABELS": str(publish_as or output),
            "report_sha256": sha256(tmp / "report.json"),
            "positive": stats["autonomous_positive"],
            "reference_positive_rate": stats["reference_positive"] / stats["reference_windows"],
            "label_rule": stats["label_rule"],
            "threshold": stats["threshold"],
            "windows": stats["autonomous_windows"],
            "timeout_windows_dropped": dropped,
            "retained_labels_changed": changed,
            "label_code_sha256": sha256(Path(value.__file__)),
        }
        save(tmp / "ready.json", ready)
        checked = audit(base, step, folder=tmp)
        require(checked["splits"].get("train_timeout", {}).get("dropped", 0) == dropped, "incomplete exclusion")
        save(tmp / "timeout_audit.json", checked)
        print(
            f"{base.name}/{step}: excluded {dropped} timeout ends, changed {changed} retained labels, "
            f"audited {checked['train_windows_checked']} windows, threshold {stats['threshold']}",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("step", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Optional existing full label revision")
    parser.add_argument("--publish-as", type=Path, help="Final directory after the verified copy is published")
    relabel(**vars(parser.parse_args()))
