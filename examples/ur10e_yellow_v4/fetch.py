import json
from pathlib import Path
import sys
import tarfile

root = Path("data/ur10e_yellow_block_slot_20261210/training_raw")
train = json.loads(
    Path("datasets/ur10e_yellow_block_slot_20261210_rtc_52_12_12/train/meta/full_windows.json").read_text()
)
with tarfile.open(fileobj=sys.stdout.buffer, mode="w|gz") as tar:
    for i in [0, 2, 4, 10, 13, 21, 29, 33, 41]:
        p = root / train[i]["raw_episode"]
        tar.add(p / "records.jsonl", arcname=f"{i}/records")
        tar.add(p / "metadata.json", arcname=f"{i}/metadata")
        for f in range(0, 500, 30) if i == 0 else [0]:
            for c in ("opst", "wrist"):
                tar.add(p / f"frames/{c}_cam/{f:06d}.png", arcname=f"{i}/{c}{f}.png")
