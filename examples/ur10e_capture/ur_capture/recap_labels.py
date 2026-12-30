"""Names for a batch of real trials, independent of the controller's per-trial session."""

from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
from pathlib import Path
import sys
import uuid


def new_session_id():
    stamp = datetime.now(timezone.utc).astimezone().strftime("%Y%m%d_%H%M%S")  # noqa: UP017
    return f"{stamp}_{uuid.uuid4().hex[:8]}"


def checkpoint_name(path, config):
    """Derive the name from the serving path, even after an in-session checkpoint switch."""
    path = Path(path)
    if config == "pi05_ur10e_yellow_cbr_full76_4000":
        return "cbr/4000"
    if config.startswith("pi05_ur10e_yellow_v3_"):
        return path.name
    name = "/".join(path.parts[-2:])
    for version in ("v4", "v5"):
        if config.startswith(f"pi05_ur10e_yellow_{version}_"):
            return f"{version}/{name}"
    return name


@dataclass(frozen=True)
class RecordingSession:
    test_session_id: str
    session_name: str
    weight_name: str
    checkpoint_name: str

    @classmethod
    def start(cls, server, *, session_id="", name="", weight=""):
        session_id = session_id or new_session_id()
        checkpoint = checkpoint_name(server["checkpoint_dir"], server["training_config"])
        return cls(session_id, name.strip() or session_id, weight.strip() or checkpoint, checkpoint)

    def describe(self, digest):
        label = self.session_name
        if label != self.test_session_id:
            label += f" ({self.test_session_id})"
        weight = self.weight_name
        if weight != self.checkpoint_name:
            weight += f" ({self.checkpoint_name})"
        return f"测试场次 {label}  |  权重 {weight}  |  SHA-256 {digest[:12]}"


if __name__ == "__main__":
    # The launcher needs an ID once per new tmux session, before any client process starts.
    print(checkpoint_name(*sys.argv[1:]) if sys.argv[1:] else new_session_id())
