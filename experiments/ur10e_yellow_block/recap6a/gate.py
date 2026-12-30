"""CPU checks using the frozen Clean run on 105. No model import or robot control."""

import json
from pathlib import Path

from engine import MODEL
from engine import NORM
from engine import Data
from engine import R
from engine import sha
from masked_loss import masked_objective
from masked_loss import micro_order
import numpy as np
from prepare import LABELS
from prepare import NORM_FILE
from prepare import PARENT
from prepare import ROOT
from prepare import VALUE
from prepare import create_plan
from press_mask import CLEAN_PLAN
from press_mask import CLEAN_SELECTION
from press_mask import digest
import torch

assert __debug__
assert Path.cwd() == ROOT
assert R.parent == ROOT / "clean"
assert sha(R.parent / "plan.npz") == CLEAN_PLAN
assert sha(R / "bundle/selection.jsonl") == CLEAN_SELECTION
assert sha(R / "value1/labels.npz") == LABELS
assert VALUE == "7796e4da93071592a9f8e8364774b68bf81c7f97a1095bcc5beb0706c7e86de3"
assert MODEL == "122789d280d8ca83899ff48ce684eac672e42740afb4efd6048e5e297fc2ea55"
assert sha(PARENT / NORM_FILE) == NORM
data = Data(images=False)
plan = create_plan(data)
with np.load(R.parent / "plan.npz") as original:
    assert all(np.array_equal(original[k], plan[k]) for k in original)
keep = plan["loss_keep"]
assert keep.sum() == 31251
assert np.all(keep[:, ::2])
assert [int((~keep[:n]).sum()) for n in (500, 1000, 2000)] == [177, 370, 749]
assert not plan["positive"][~keep].any()
assert not data.demo[plan["indices"][~keep]].any()
chosen = data.ep[plan["indices"][~keep]]
assert len(np.unique(chosen)) == 10
for world in [4]:
    assert sorted(g for order in micro_order(world) for g in order) == list(range(8))
    for flags in np.unique(keep, axis=0):
        mask = torch.from_numpy(flags)
        theta = torch.linspace(0.2, 1.7, 16, dtype=torch.float64, requires_grad=True)
        grad_ref = torch.autograd.grad(theta[mask].square().mean(), theta)[0]
        total = 0
        for order in micro_order(world):
            for i in order:
                p = slice(2 * i, 2 * i + 2)
                _, loss = masked_objective(theta[p].square(), mask[p], int(mask.sum()), world)
                total += loss / world
        total.backward()
        torch.testing.assert_close(grad_ref, theta.grad, rtol=1e-12, atol=1e-12)
        assert torch.count_nonzero(theta.grad[~mask]) == 0
print(
    json.dumps(
        {
            "active": int(keep.sum()),
            "masked": int((~keep).sum()),
            "patterns": len(np.unique(keep, axis=0)),
            "press_episodes": len(set(chosen)),
            "same_clean_schedule": True,
            "zero_masked_grad": True,
            "unchanged_conditioned": int(plan["conditional"].sum()),
            "value": VALUE,
            "norm": NORM,
            "parent": MODEL,
            "keep_sha256": digest(keep.tobytes()),
        }
    )
)
