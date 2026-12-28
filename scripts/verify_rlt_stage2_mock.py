"""Run the canonical G1-G8 gates plus read-only local and loopback shadow replay."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
from unittest.mock import patch

import rlt_stage2_verify_mock as gates
import shadow_test_rlt_stage2 as shadow
import torch


def verify_shadow(root):
    def check(name, *options, status="PASS"):
        path = root / f"{name}.json"
        rc = shadow.main(["--mock", "--out-json", str(path), *options])
        assert rc == 0
        result = json.loads(path.read_text())
        assert result["status"] == status
        assert result["valid_outputs"] == result["count"]
        assert result["latency_ms"]["steady"]["p95"] > 0
        return result

    local = check("local")
    assert local["max_abs_diff"] == 0
    assert [f["t"] for f in local["frames"]] == list(range(10))
    assert local["rmse"]["position_mm"] < 1e-4
    policy = gates.RLTStage2Policy(shadow.SyntheticRuntime(), mode="rlt_actor")
    with gates.websocket(policy) as client, patch.object(policy, "infer", wraps=policy.infer) as spy:
        port = client._ws.remote_address[1]  # noqa: SLF001 -- loopback test server uses an ephemeral port.
        remote = check("ws", "--ws-host", "127.0.0.1", "--ws-port", str(port))
        assert remote["mode"] == "ws"
        assert remote["max_abs_diff"] is None
        assert remote["rmse"] == local["rmse"]
        assert spy.call_count == 10
        assert all(set(call.args[0]) == {"image", "wrist_image", "state", "prompt"} for call in spy.call_args_list)

    # A nonzero proposal outside a tight test box must remain visible despite safe fallback.
    c = shadow.Stage2Config(chunk_length=20)
    policy = gates.RLTStage2Policy(shadow.SyntheticRuntime(), c)
    torch.nn.init.constant_(policy.actor.head.bias, 0.5)
    path = root / "actor_latest.pt"
    torch.save(
        {"config": asdict(c), "identity": policy.runtime.identity, "step": 2, "actor": policy.actor.state_dict()}, path
    )
    trained = check(
        "trained",
        "--actor-path",
        str(path),
        "--chunk-length",
        "20",
        "--stride",
        "2",
        "--max-frames",
        "3",
        "--workspace",
        "-1",
        "1",
        "-0.0001",
        "0.0001",
        "-1",
        "1",
        status="WARN",
    )
    assert [f["t"] for f in trained["frames"]] == [0, 2, 4]
    assert 0 < trained["max_abs_diff"] <= 0.05
    assert trained["guard_reasons"] == {"workspace": 3}
    assert trained["safe_fallbacks"] == 3
    assert trained["proposal_rmse"]["position_mm"] > trained["rmse"]["position_mm"]
    print("Shadow PASS local=10 ws=10 actor_C20=3 safe_fallbacks=3")


if __name__ == "__main__":
    gates.main()
    with tempfile.TemporaryDirectory() as directory:
        verify_shadow(Path(directory))
