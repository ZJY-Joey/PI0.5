"""Real-only UR10e RECAP. Keep separate from the mixed V5 dataset and recipes."""

import re

from openpi.training.recap import HORIZON
from openpi.training.recap import require
from openpi.training.recap import verify_rollout as _verify_rollout

CONFIG = "pi05_ur10e_yellow_real_recap"
ASSET = "yellow_real_recap/train"
REAL_PARENT = re.compile(
    r"pi05_ur10e_yellow_block_slot1_(?:rtc_(?:52_12_12|full76)_)?(?:action_expert|vlm_lora(?:_from_base)?)"
)


def real_policy(name):
    return isinstance(name, str) and (name == CONFIG or REAL_PARENT.fullmatch(name) is not None)


def timeout_end(row, start):
    """Match the one complete action window containing the final timeout event."""
    return (
        start + HORIZON == row["length"]
        and (
            row["terminal_reason"] == "timeout"
            or (row["terminal_reason"] == "completed" and row["length"] == row["limit"])
        )
        and not row["success"]
        and not row.get("assisted", False)
    )


def verify_rollout(cache, row):
    require(re.fullmatch(r"[a-zA-Z0-9_-]+", row["name"]), "invalid trial ID")
    _verify_rollout(cache, row)
