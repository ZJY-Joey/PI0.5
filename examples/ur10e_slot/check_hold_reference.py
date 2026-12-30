"""Validate an explicitly selected legacy-sim adapter without loading model weights."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from gripper_pos import LegacyInput  # noqa: E402

if __name__ == "__main__":
    root = Path(sys.argv[1]) / "assets/ur10e_yellow_block_slot_20261210_rtc_full76/train"
    try:
        LegacyInput(root / "norm_stats.json", measured_hold_pos=float(sys.argv[2]))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
