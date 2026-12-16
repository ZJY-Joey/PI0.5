"""Compare two CPU ranks with one global batch. Run via torchrun --standalone --nproc-per-node 2."""

import itertools
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist

from examples.ur10e_recap.test_pipeline import Probe
from openpi.training.recap import policy


class Pool:
    @staticmethod
    def draw(rng):
        return int(rng.integers(7)), int(rng.integers(100)), 1


class Old:
    nsim = 257

    def __len__(self):
        return 340


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    assert dist.get_world_size() == 2
    raw = SimpleNamespace(old=Old(), extra={1: Pool(), 3: Pool()})
    model = torch.nn.parallel.DistributedDataParallel(Probe())
    for name, (counts, fractions) in policy.RECIPES.items():
        ref_order = policy.Order(raw, counts, 42, 0, 1)
        sharded = policy.Order(raw, counts, 42, rank, 2, step=3)
        expected = list(itertools.islice(ref_order, 32 * 3, 32 * 4))
        assert list(itertools.islice(sharded, 16)) == expected[rank::2]
        source = torch.from_numpy(np.array(expected)[:, 0])
        x = torch.arange(32 * 50 * 7).float().reshape(32, 50, 7) / 10000
        w = torch.ones(32, 50)
        w[::2] = 0.1
        w[1::2, 10] = 0.0
        w[::2][source[::2] == 2] = 0.0
        ref = Probe()
        full = policy.weighted_rtc(ref, None, x, w, source, fractions)[0]
        full.backward()
        local = policy.weighted_rtc(model, None, x[rank::2], w[rank::2], source[rank::2], fractions)[0]
        local.backward()
        torch.testing.assert_close(local, full)
        torch.testing.assert_close(model.module.scale.grad, ref.scale.grad)
        model.zero_grad(set_to_none=True)
        if rank == 0:
            print("PASS", name, "loss", local.item(), "gradient", ref.scale.grad.item())
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
