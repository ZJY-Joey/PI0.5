"""Read-only checkpoint checks. Called by health.sh, with no accelerator context."""

import datetime
import json
import math
import os
from pathlib import Path
import re

exp = Path(os.environ["YELLOW_ROOT"])
store = Path(os.environ["PI05_STORAGE"]) / "outputs/ur10e_vegetable/yellow_block_v3_calibrated"
result = {"updated_utc": datetime.datetime.now(datetime.UTC).isoformat()}
for gpu, variant in [(6, "sim"), (7, "mix")]:
    variant_path = store / f"pi05_ur10e_yellow_v3_{variant}" / f"yellow-block-v3-{variant}"
    name = f"ppu0{gpu}"
    run = result[name] = {"status": (exp / f"{name}.status").read_text().strip(), "path": str(variant_path)}
    with (exp / f"{name}.log").open("rb") as f:
        f.seek(max(0, os.fstat(f.fileno()).st_size - 300000))
        log = f.read().decode(errors="ignore")
    samples = re.findall(r"loss=([^,]+), lr=([^,]+), step=(\d+)", log)
    if samples:
        run["last_step"] = int(samples[-1][-1])
        by_step = {int(step): loss for loss, lr, step in samples}
        run["recent_loss"] = list(by_step.values())[-10:]
        run["lr"] = samples[-1][1]
    run["log_alert"] = bool(re.search("Traceback|RuntimeError|loss[=: ]+(nan|inf)|out of memory", log, re.IGNORECASE))
    val = variant_path / "validation.jsonl"
    if val.exists():
        metrics = [json.loads(line) for line in val.read_text().splitlines() if line.endswith("}")]
        if metrics:
            run.update(latest_validation=metrics[-1], best_validation=min(metrics, key=lambda m: m["val_loss_rtc"]))
    run["checkpoints"] = {}
    for step in [5000, 7000, 9000, 11000]:
        d = variant_path / str(step)
        if not d.is_dir():
            continue
        weights = d / "model.safetensors"
        if not weights.is_file():
            continue
        with weights.open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            assert 0 < size < 100000000
            header = json.loads(f.read(size))
        tensors = [t for k, t in header.items() if k != "__metadata__"]
        valid = max(t["data_offsets"][1] for t in tensors) + size + 8 == weights.stat().st_size
        valid = valid and all(
            (d / key).is_file() and (d / key).stat().st_size > 0
            for key in ("optimizer.pt", "metadata.pt", f"assets/yellow_v3_{variant}/train/norm_stats.json")
        )
        run["checkpoints"][step] = {"valid": valid, "tensors": len(tensors), "bytes": weights.stat().st_size}
    test = variant_path / "test_11000.json"
    if test.is_file():
        run["test"] = json.loads(test.read_text())
    run["verified"] = (
        len(run["checkpoints"]) == 4
        and all(v["valid"] for v in run["checkpoints"].values())
        and all(math.isfinite(run.get("test", {}).get(k, {}).get("test_loss_rtc", math.nan)) for k in ["sim", "real"])
    )
tmp = exp / f"report.{os.getpid()}.tmp"
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(exp / "report.json")
