"""Freeze a verified, cumulative D/V snapshot for the value model on MYK."""

from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import io
import json
import os
import shutil
from zipfile import ZipFile

from cadence import STEPS
from cadence import through
from export_sim_recap import convert
from openpi.training.recap import new_directory
from openpi.training.recap.prepare import check_split
from shared import ROOT
from shared import RUN
from shared import read
from shared import require
from shared import write
import watch

BASE = RUN / "recap_fit_v2"
REAL = BASE / "tmp-real"  # Large derived files stay outside the external SSD mirror.
LABELS = BASE / "labels"


def completed():
    result = []
    for step in STEPS:
        if not (ROOT / str(step) / "DV.done").is_file():
            break
        result.append(step)
    return result


def frozen_rows(last):
    # The watcher atomically replaces the zip. Hold one reader for the entire check.
    rows = []
    scenes = set()
    with ZipFile(RUN / "recap_value_v2/public/targets.zip") as archive:
        summary = json.loads(archive.read("summary.json"))
        require(
            summary["run"] == RUN.name
            and summary["schema"] == watch.VERSION
            and summary["limit"] == watch.LIMIT
            and summary["value_code_sha256"] == watch.CODE,
            "incompatible return targets",
        )
        csv_rows = list(csv.DictReader(io.StringIO(archive.read("episodes.csv").decode("utf-8-sig"))))
        labels = {(int(x["step"]), x["case"]): x for x in csv_rows}
        require(len(labels) == len(csv_rows), "duplicate target")
        for step in through(last):
            root = ROOT / str(step)
            done = read(root / "DV.done")
            require(done["step"] == step and done["ready"], "unfinished round")
            model = read(root / "checkpoint.json")["sha256"]["model.safetensors"]
            for group, split in watch.SPLITS.items():
                index = read(root / "recap" / f"{group}.json")
                require(index["group"] == group and index["step"] == step, "wrong round")
                require(len(index["episodes"]) == index["counts"]["n"] > 0, "incomplete index")
                for row in index["episodes"]:
                    if not row["usable_for_value"]:
                        continue
                    case = row["case"]
                    item = labels.get((step, case))
                    require(item is not None, f"waiting for targets at {step}/{case}")
                    require(
                        row["model_sha256"] == model
                        and row["split"] == split
                        and case.startswith(group)
                        and row["path"] == f"rounds/{step}/recap/{group}/{case}"
                        and all(
                            item[k] == str(row[k])
                            for k in (
                                "split",
                                "model_id",
                                "model_sha256",
                                "success",
                                "length",
                                "scene_sha256",
                                "trajectory_sha256",
                                "terminal",
                                "path",
                            )
                        ),
                        f"stale or misassigned trajectory at {step}/{case}",
                    )
                    if group == "D":
                        require(row["scene_sha256"] not in scenes, "duplicate D placement")
                        scenes.add(row["scene_sha256"])
                    # The training loader recomputes returns. Verify every target, not only the last frame.
                    expected = watch.csv_frames(*watch.targets(row["length"], row["success"]))
                    require(
                        hashlib.sha256(expected).hexdigest() == item["labels_sha256"]
                        and archive.read(item["labels"]) == expected,
                        f"target mismatch for {step}/{case}",
                    )
                    rows.append(
                        dict(
                            row,
                            step=step,
                            labels_sha256=item["labels_sha256"],
                            advantage_reference=step == last and group == "D",
                        )
                    )
        require(not any(r["scene_sha256"] in scenes for r in rows if r["split"] == "val"), "D/V overlap")
        require({(r["step"], r["case"]) for r in rows} == {k for k in labels if k[0] <= last}, "index mismatch")
    return rows


def verify_rows(prepared, rows):
    require(len(prepared) == len(rows), "incomplete cache")
    require(len({r["name"] for r in prepared}) == len(rows), "duplicate rollout names")
    for copied, source in zip(prepared, rows, strict=True):
        require(all(copied[k] == v for k, v in source.items()), "frozen source changed")
    check_split(prepared)


def snapshot(step):
    rows = frozen_rows(step)
    out = REAL / str(step)
    if out.is_dir():
        verify_rows(read(out / "manifest.json"), rows)
        return out
    # Reuse verified imagery and applied commands only. Targets and membership
    # in the current calibration set belong to the new revision.
    prior = [
        run / str(s)
        for run in (RUN / "recap_fit_v1/tmp-real", REAL)
        for s in through(step)
        if (run / str(s) / "manifest.json").is_file()
    ]
    saved = read(prior[-1] / "manifest.json") if prior else []
    old = []
    for cached, source in zip(saved, rows[: len(saved)], strict=True):
        require(
            all(cached[k] == v for k, v in source.items() if k not in ("labels_sha256", "advantage_reference")),
            "old cache input changed",
        )
        old.append({**cached, **source})
    pending = rows[len(old) :]
    space = sum(r["length"] * 2 * 168 * 224 * 3 for r in pending)
    require(shutil.disk_usage(BASE).free > space + (128 << 30), "insufficient cache space")
    print(f"{step}: reusing {len(old)}, exporting {len(pending)} verified autonomous episodes", flush=True)
    with new_directory(out) as tmp:
        cache = tmp / "cache"
        cache.mkdir()
        for row in old:
            for suffix in (".npy", ".npz"):
                name = row["name"] + suffix
                os.link(prior[-1] / "cache" / name, cache / name)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for i, row in enumerate(pool.map(lambda r: convert(r, cache), pending), 1):
                old.append(row)
                if i % 50 == 0:
                    print(f"exported {i}/{len(pending)}", flush=True)
        verify_rows(old, rows)
        write(tmp / "manifest.json", old)
    return out


if __name__ == "__main__":
    print(snapshot(completed()[-1]))
