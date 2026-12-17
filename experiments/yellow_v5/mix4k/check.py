"""Read-only training input checks against already verified branches on MYK. No update."""

import dataclasses
from itertools import islice
from pathlib import Path
import tempfile

from cadence import STARTS
from cadence import STEPS
from pools import build_pool
from pools import inspect_source
from shared import M4
from shared import RUN
from shared import require
from shared import write
import torch
from train import Order
from train import Round
from train import cfg_for
from train import merged_pool
from train import policy
from train import yellow_v3


def main():
    with tempfile.TemporaryDirectory(dir=RUN) as d:
        tmp = Path(d)
        out = tmp / "4000"
        out.mkdir()
        rows = [inspect_source(4000, "D", i, 0) for i in [1, 2, 3, 4, 8]]
        info = build_pool(4000, rows, out / "pool")
        write(out / "chain.json", [info])
        require(info["accepted"] == 4, "expected 4 of 5")
        stage = Round(4000, pool_root=tmp)
        cfg = dataclasses.replace(cfg_for(4000), num_workers=0)
        pool = merged_pool(4000, stage.chain, root=tmp)
        raw = policy.Windows(yellow_v3.Episodes("train", ["sim", "real"]), {1: pool})
        ref = iter(yellow_v3.BatchOrder(raw.old, 32, cfg.seed, mix=True, real_count=3, rank=0, world_size=1))

        list(islice(ref, 4000 * 32))
        for start, end in zip(STARTS, STEPS[1:], strict=True):
            order = iter(Order(raw, cfg.seed, 0, 1, start))
            for _ in range(end - start):
                goal = list(islice(ref, 32))
                actual = list(islice(order, 32))
                require([t for s, _, t, _ in actual if s != 1] == goal[:23] + goal[29:], "V4 order drift")
        print("Order matches Mix4k through 8k for all retained windows")
        counts = []
        for rank in range(4):
            batches, dc, _ = stage.make_loader(cfg, rank, 4)
            obs, a, weights, src, indicator = next(batches)
            require(
                a.shape == (8, 50, 32)
                and torch.isfinite(a).all()
                and torch.isfinite(obs.state).all()
                and (weights >= 0).all()
                and not indicator.any(),
                "bad training data",
            )
            counts.append(torch.bincount(src, minlength=4))
        totals = torch.stack(counts).sum(0).tolist()
        require(totals == [23, 6, 3, 0], "wrong number of examples")
        print("4-rank global counts", totals, "asset", dc.asset_id)
        original = torch.load(M4 / "optimizer.pt", map_location="cpu", mmap=True, weights_only=False)
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": [
                        torch.nn.Parameter(original["state"].get(i, {}).get("exp_avg", torch.empty(0)))
                        for i in g["params"]
                    ]
                }
                for g in original["param_groups"]
            ]
        )
        require(
            [i for g in original["param_groups"] for i in g["params"] if i not in original["state"]]
            == list(range(452, 460)),
            "unexpected unused parameters",
        )
        stage.restore_optimizer(optimizer, 0, "cpu")
        print("AdamW OK", len(optimizer.state))


if __name__ == "__main__":
    main()
