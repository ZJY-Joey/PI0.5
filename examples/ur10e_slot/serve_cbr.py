"""Serve the full76 CBR delta over the existing OpenPI WebSocket protocol."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import checkpoint
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class CbrPolicy:
    def __init__(self, runtime, control_hz):
        self.runtime = runtime
        self.control_hz = control_hz

    def camera(self, image):
        if self.control_hz == 60:
            return image
        # Match the original CBR HTTP client's JPEG-95 round trip before letterboxing.
        from serve_rtc_policy import _decode_image_b64
        from ur10e_pi05_rtc.http_client import encode_rgb_jpeg_b64

        return _decode_image_b64(encode_rgb_jpeg_b64(image))

    def infer(self, obs):
        delay = obs["prefix_delay"]
        prefix = obs.get("prefix_actions")
        if type(delay) is not int or not 0 <= delay <= min(15, self.runtime.cfg["rtc_max_delay"]):
            raise ValueError("Invalid trained RTC prefix delay")
        if self.control_hz == 60 and delay not in (0, 5):
            raise ValueError("60 Hz RTC requires a five-frame prefix after startup")
        if delay and (np.shape(prefix) != (delay, 7) or not np.isfinite(prefix).all()):
            raise ValueError("Invalid committed RTC prefix")
        if not delay and prefix is not None:
            raise ValueError("Unexpected startup prefix")
        if np.shape(obs["state"]) != (7,) or not np.isfinite(obs["state"]).all():
            raise ValueError("Invalid robot state")
        actions, _ = self.runtime.infer(
            self.camera(obs["image"]),
            self.camera(obs["wrist_image"]),
            obs["state"],
            prev_chunk_physical=prefix,
            inference_delay=delay,
            prompt=obs["prompt"],
        )
        if actions.shape != (50, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid CBR actions")
        return {"actions": actions}

    def warmup(self):
        # Exercise both kernels before /healthz opens. No camera or robot connection.
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        state = np.array(self.runtime.norm_stats["state"]["mean"], dtype=np.float32)
        obs = {"image": frame, "wrist_image": frame, "state": state, "prompt": checkpoint.CBR_PROMPT}
        actions = self.infer(dict(obs, prefix_delay=0))["actions"]
        self.infer(dict(obs, prefix_delay=5, prefix_actions=actions[:5]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--control-hz", type=int, choices=(30, 60), default=30)
    parser.add_argument("--denoise-steps", type=int, default=10)
    args = parser.parse_args()
    path = args.checkpoint.resolve()
    config = checkpoint.resolve_cbr(path)
    cfg = json.loads((path / "config.json").read_text())
    sys.path.insert(0, str(args.root.resolve() / "scripts"))
    from serve_rtc_policy import UR10eRTCPolicyRuntime

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    print(f"Loading {path / checkpoint.CBR_FILE} over {cfg['base_weights']}", flush=True)
    policy = CbrPolicy(
        UR10eRTCPolicyRuntime(
            path,
            checkpoint.CBR_FILE,
            default_rtc_mode="trained",
            default_num_steps=args.denoise_steps,
            default_execution_horizon=15,
        ),
        args.control_hz,
    )
    policy.warmup()
    metadata = {
        "training_config": config,
        "checkpoint_dir": str(path),
        "checkpoint_file": checkpoint.CBR_FILE,
        "model_sha256": sha256(path / checkpoint.CBR_FILE),
        "base_weights_sha256": sha256(Path(cfg["base_weights"])),
        "norm_stats_sha256": sha256(path / "norm_stats.json"),
        "rtc": True,
        "rtc_mode": "v2",
        "rtc_training_max_delay": cfg["rtc_max_delay"],
        "rtc_denoise_steps": args.denoise_steps,
        "policy_control_hz": args.control_hz,
    }
    if args.control_hz == 30:
        metadata.update(rtc_queue="AsyncRTCActionQueue", execution_horizon=15)
        mode = "30 Hz, CBR AsyncRTCActionQueue, 15 steps"
    else:
        metadata.update(inference_hz=7, first_control_ticks=12)
        mode = "60 Hz servo, 7 Hz RTC"
    print(f"CBR 4000 ready on 127.0.0.1:{args.port} ({mode})", flush=True)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    main()
