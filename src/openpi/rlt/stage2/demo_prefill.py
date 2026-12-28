"""Build the 220-demonstration pool from the exact Stage 1 export split."""

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np

from openpi.rlt.config import read
from openpi.rlt.config import split
from openpi.rlt.stage2.buffer import EpisodeTransitionBuilder
from openpi.rlt.stage2.buffer import Observation
from openpi.rlt.stage2.buffer import save_rows
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import check_disk
from openpi.rlt.stage2.vla_runtime import FrozenVLAStage2Runtime


def episode(path, length, runtime, batch_size):
    from PIL import Image  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    states = []
    actions = []
    features = []
    parquet = pq.ParquetFile(path)
    for batch in parquet.iter_batches(batch_size=batch_size, columns=["image", "wrist_image", "state", "actions"]):
        frames = batch.to_pylist()
        for frame in frames:
            for k in ("image", "wrist_image"):
                with Image.open(BytesIO(frame[k]["bytes"])) as image:
                    frame[k] = np.asarray(image.convert("RGB"))
            states.append(frame["state"])
            actions.append(frame.pop("actions"))
        features.extend(runtime.encode_demo(frames).astype(np.float16))
    if len(states) != length or not np.isfinite(features).all():
        raise ValueError(f"invalid episode {path}")
    norm = runtime.normalize_actions(actions)
    states = runtime.normalize_state(states)
    c = runtime.c.chunk_length
    # Demonstrations are interventions. At the end only the masked terminal bootstrap needs padding.
    padded = np.pad(norm, ((0, c), (0, 0)), mode="edge")
    obs = [Observation(z, s, padded[i : i + c]) for i, (z, s) in enumerate(zip(features, states, strict=True))]
    rows = EpisodeTransitionBuilder(runtime.c).build(obs, norm[:-1], ["demo"] * (length - 1), success=True)
    if not rows:
        raise ValueError(f"no valid demo windows in {path}")
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("rlt-dir", "vla-dir", "dataset-root", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--chunk-length", type=int, default=10)
    args = p.parse_args()
    check_disk(args.out.parent, external=True)
    if args.out.exists():
        raise FileExistsError(args.out)
    c = Stage2Config(chunk_length=args.chunk_length)
    runtime = FrozenVLAStage2Runtime(args.rlt_dir, args.vla_dir, c, args.device)
    plan = split(args.dataset_root)
    if plan != read(args.rlt_dir / "split.json") or len(plan["episodes"]) != 220:
        raise ValueError("Stage 1 split mismatch")
    rows = []
    for i, item in enumerate(plan["episodes"], 1):
        rows.extend(episode(args.dataset_root / item["path"], item["length"], runtime, args.batch_size))
        print(f"{i}/220 episodes, {len(rows)} transitions", flush=True)
    save_rows(args.out, rows, runtime.identity)


if __name__ == "__main__":
    main()
