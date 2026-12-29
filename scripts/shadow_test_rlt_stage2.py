"""只读回放录制观测。每次只移动观测窗口。永远不执行预测动作。"""

# ruff: noqa: PLC0415 -- WebSocket replay needs neither Torch nor model dependencies.
import argparse
from collections import Counter
from collections import deque
from contextlib import contextmanager
from io import BytesIO
import json
from pathlib import Path
import re
import signal
import sys
import time

import numpy as np

from openpi.rlt.config import PROMPT
from openpi.rlt.stage2.config import RewardConfig
from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import check_disk
from openpi.rlt.stage2.safety import SafetyAbortError
from openpi.rlt.stage2.safety import UR10eSafetyGuard
from openpi.rlt.stage2.safety import bound_gripper
from openpi.rlt.stage2.safety import quaternion


def episode_path(root, index):
    # Per-day LeRobot indices restart at zero. The combined Stage 1 order is 1222, then 1223.
    if (root / "data").is_dir():
        matches = list(root.glob(f"data/chunk-*/episode_{index:06d}.parquet"))
        if len(matches) == 1:
            return matches[0]
    else:
        folder = root / "datasets/ur10e_yellow_block_slot_20261210"
        paths = sorted(folder.glob("teleop122[23]/data/chunk-*/episode_*.parquet"))
        if len(paths) == 220 and index < len(paths):
            return paths[index]
    raise ValueError(f"无法唯一定位回合 {index}。请检查 LeRobot 根目录 {root}")


def recorded(path):
    from PIL import Image
    import pyarrow.parquet as pq

    with pq.ParquetFile(path) as reader:
        for batch in reader.iter_batches(batch_size=16, columns=["image", "wrist_image", "state", "actions"]):
            for row in batch.to_pylist():
                for k in ("image", "wrist_image"):
                    with Image.open(BytesIO(row[k]["bytes"])) as image:
                        row[k] = np.asarray(image.convert("RGB"))
                row["state"] = np.asarray(row["state"], dtype=np.float32)
                row["prompt"] = PROMPT
                action = np.asarray(row.pop("actions"), dtype=np.float32)
                yield row, action


def synthetic(n):
    for i in range(n):
        state = np.zeros(7, np.float32)
        state[0] = i * 0.0008
        action = state.copy()
        action[0] = (i + 1) * 0.0008
        yield (
            {
                "image": np.full((224, 224, 3), i % 256, np.uint8),
                "wrist_image": np.zeros((224, 224, 3), np.uint8),
                "state": state,
                "prompt": PROMPT,
            },
            action,
        )


def windows(rows, c, stride, limit):
    window = deque(maxlen=c)
    for i, (obs, truth) in enumerate(rows):
        for v in (obs["state"], truth):
            if v.shape != (7,) or not np.isfinite(v).all():
                raise ValueError(f"无效的 7D 录制数据 (t={i})")
        window.append((obs, truth))
        t = i + 1 - c
        if t >= 0 and t % stride == 0:
            yield t, window[0][0], np.stack([a for _, a in window])
            if t // stride + 1 >= limit:
                break


class SyntheticRuntime:
    device = "cpu"
    identity = "synthetic-stage2"

    def assert_all_frozen(self):
        # This fixture has no trainable parameters.
        pass

    def extract_token_and_ref_actions(self, obs):
        from openpi.rlt.stage2.buffer import Observation

        state = obs["state"]
        ref = np.tile(state, (50, 1))
        ref[:, 0] += np.arange(1, 51) * 0.0008
        return Observation(np.zeros(2048, np.float32), state, ref * 100)

    def unnormalize_actions(self, x):
        return x / 100


class LocalShadow:
    """Observe the actual Actor inputs and outputs before any physical fallback on the same VLA sample."""

    def __init__(self, args, safety):
        import torch

        from openpi.rlt.stage2.policy_wrapper import RLTStage2Policy
        from openpi.rlt.stage2.vla_runtime import FrozenVLAStage2Runtime

        if args.mock:
            torch.set_num_threads(2)
        c = Stage2Config(chunk_length=args.chunk_length, safety=safety)
        if args.actor_path:
            values = torch.load(args.actor_path, map_location="cpu", weights_only=True)["config"].copy()
            values["safety"] = safety
            values["reward"] = RewardConfig(**values["reward"])
            c = Stage2Config(**values)
            if c.chunk_length != args.chunk_length or c.z_rl_dim != 2048:
                raise ValueError("Actor 的 C 或 RL Token 维度不匹配")
        runtime = (
            SyntheticRuntime() if args.mock else FrozenVLAStage2Runtime(args.rlt_dir, args.vla_dir, c, args.device)
        )
        self.identity = runtime.identity
        self.policy = RLTStage2Policy(runtime, c, actor_path=args.actor_path, mode="rlt_actor", monitor=self)
        if args.actor_path:
            if not self.policy.reload():
                raise FileNotFoundError(args.actor_path)
            self.policy.actor_path = None  # Pin the evaluated version for the whole episode.
        self.hook = self.policy.actor.register_forward_hook(self.capture)
        self.limit = c.residual_limit if args.actor_path else 0.0
        self.snapshot = None
        self.pair = None

    def capture(self, _module, inputs, output):
        self.pair = (inputs[2], output)

    def observe(self, step, obs, info, start, baseline, raw, actions, reason):
        self.snapshot = baseline, raw, actions, reason

    def predict(self, obs, row):
        self.snapshot = self.pair = None
        started = time.perf_counter()
        try:
            result = self.policy.predict(obs)
            row["gripper_clipped"] = result["gripper_clipped"]
        except SafetyAbortError:
            if self.snapshot is None:
                raise
        row["ms"] = (time.perf_counter() - started) * 1000
        baseline, raw, actions, reason = self.snapshot
        ref, proposal = self.pair
        delta = (proposal.double() - ref.double()).cpu().numpy()
        maximum = float(np.max(np.abs(delta)))
        row.update(
            step=self.policy.step,
            mode=self.policy.mode,
            residual_limit=self.limit,
            max_abs_diff=maximum,
            residual_l2=float(np.linalg.norm(delta)),
            residual_ok=maximum <= self.limit,
        )
        if not row["residual_ok"]:
            row["errors"].append("residual")
        return actions, reason, baseline, raw

    def close(self):
        self.hook.remove()
        self.policy.monitor = None


@contextmanager
def deadline(seconds):
    # The stock client retries refused connections indefinitely. Bound this CLI's wait.
    def expired(*_):
        raise TimeoutError("影子服务连接或响应超时")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


class RemoteShadow:
    """One ordinary inference per frame. Never send episode, record or checkpoint requests."""

    def __init__(self, args):
        self.args = args
        self.client = None
        self.identity = None
        self.connect()

    def connect(self):
        from openpi_client.websocket_client_policy import WebsocketClientPolicy

        with deadline(15):
            self.client = WebsocketClientPolicy(self.args.ws_host or "127.0.0.1", self.args.ws_port or 8765)
        meta = self.client.get_server_metadata()
        if (
            meta.get("action_horizon") != 50
            or meta.get("execution_horizon") != self.args.chunk_length
            or not meta.get("identity")
            or (self.identity and self.identity != meta["identity"])
        ):
            self.close()
            raise ValueError("Stage 2 服务身份或动作跨度不匹配")
        self.identity = meta["identity"]

    def predict(self, obs, row):
        if self.client is None:
            self.connect()
        started = time.perf_counter()
        try:
            with deadline(120):
                result = self.client.infer(obs)
        except RuntimeError as exc:
            row["ms"] = (time.perf_counter() - started) * 1000
            # WebsocketPolicyServer sends the traceback and closes on an abort.
            match = re.search(r"SafetyAbortError: (\w+)\s*$", str(exc))
            if not match:
                raise
            self.close()
            return None, match[1], None, None
        row.update(ms=(time.perf_counter() - started) * 1000, step=result["step"], mode=result["mode"])
        if "gripper_clipped" in result:
            row["gripper_clipped"] = result["gripper_clipped"]
        return np.asarray(result["actions"]), result["fallback"], None, None

    def close(self):
        if self.client is not None:
            self.client._ws.close()  # noqa: SLF001 -- no public close on WebsocketClientPolicy
            self.client = None


def rmse(actions, truth):
    a = actions[: len(truth)].astype(np.float64)
    b = truth.astype(np.float64)
    diff = a - b
    # q and -q represent the same orientation, including across rotation-vector branch cuts.
    dot = np.sum(quaternion(a[:, 3:6]) * quaternion(b[:, 3:6]), axis=1)
    angles = 2 * np.arccos(np.minimum(1.0, np.abs(dot)))
    return {
        "position_mm": float(np.sqrt(np.mean(np.sum(diff[:, :3] ** 2, axis=1))) * 1000),
        "rotation_rad": float(np.sqrt(np.mean(angles**2))),
        "gripper": float(np.sqrt(np.mean(diff[:, 6] ** 2))),
    }


def evaluate(model, guard, t, obs, truth):
    row = {"t": t, "errors": [], "safe_fallback": False, "guard_reason": None}
    actions, reason, baseline, raw = model.predict(obs, row)
    row["guard_reason"] = reason
    if raw is not None and raw.shape == (50, 7) and np.isfinite(raw).all():
        row["proposal_rmse"] = rmse(raw, truth)
        row["raw_gripper_range"] = [float(raw[:, 6].min()), float(raw[:, 6].max())]
    if actions is None:
        row["errors"].append("abort")
    elif actions.shape != (50, 7) or not np.isfinite(actions).all():
        row["errors"].append("shape" if actions.shape != (50, 7) else "nonfinite")
    else:
        row["shape"] = list(actions.shape)
        row["rmse"] = rmse(actions, truth)
        lo, hi = float(actions[:, 6].min()), float(actions[:, 6].max())
        row["gripper_range"] = [lo, hi]
        if lo < -1 or hi > 1:
            row["errors"].append("gripper_range")
        # The remote protocol exposes only the guarded actions. Deviation is checked by the server.
        reference = bound_gripper(baseline) if baseline is not None else actions
        issue = guard.reason(actions, obs["state"], reference)
        if issue:
            row["guard_reason"] = reason or issue
            row["errors"].append(issue)
        if reason:
            if baseline is not None and not np.array_equal(actions, reference):
                row["errors"].append("invalid_fallback")
            row["safe_fallback"] = not issue and "invalid_fallback" not in row["errors"] and -1 <= lo <= hi <= 1
    row["status"] = "FAIL" if row["errors"] else "WARN" if reason else "PASS"
    return row


def aggregate(frames, key):
    scores = [f[key] for f in frames if key in f]
    if not scores:
        return None
    return {k: float(np.sqrt(np.mean([s[k] ** 2 for s in scores]))) for k in scores[0]}


def timing(ms):
    return dict(zip(("p50", "p95", "max"), np.percentile(ms, [50, 95, 100]).tolist(), strict=True)) if ms else None


def summarize(args, model, frames, path):
    if not frames:
        raise ValueError("回合不足一个完整动作块")
    reasons = Counter(f["guard_reason"] for f in frames if f["guard_reason"])
    errors = Counter(e for f in frames for e in f["errors"])
    ms = [f["ms"] for f in frames]
    grips = [f["gripper_range"] for f in frames if "gripper_range" in f]
    clipped = [f["gripper_clipped"] for f in frames if "gripper_clipped" in f]
    return {
        "status": "FAIL" if errors else "WARN" if reasons else "PASS",
        "mode": "ws" if isinstance(model, RemoteShadow) else "local",
        "identity": model.identity,
        "actor_path": str(args.actor_path) if args.actor_path else None,
        "device": None if isinstance(model, RemoteShadow) else args.device,
        "episode": str(path) if path else "mock",
        "episode_index": args.episode_index,
        "chunk_length": args.chunk_length,
        "stride": args.stride,
        "count": len(frames),
        "workspace": args.workspace,
        "errors": dict(errors),
        "guard_reasons": dict(reasons),
        "intercepted": sum(reasons.values()),
        "safe_fallbacks": sum(f["safe_fallback"] for f in frames),
        "valid_outputs": len(grips),
        "gripper_clipped": sum(clipped) if clipped else None,
        "gripper_range": [min(g[0] for g in grips), max(g[1] for g in grips)] if grips else None,
        "max_abs_diff": max((f["max_abs_diff"] for f in frames if "max_abs_diff" in f), default=None),
        "max_residual_l2": max((f["residual_l2"] for f in frames if "residual_l2" in f), default=None),
        "rmse": aggregate(frames, "rmse"),
        "proposal_rmse": aggregate(frames, "proposal_rmse"),
        "latency_ms": {"first": ms[0], "steady": timing(ms[1:]), "all": timing(ms)},
        "frames": frames,
    }


def display(report):
    n = report["count"]
    ws = report["mode"] == "ws"
    print(
        f"[{report['status']}] {'WebSocket' if ws else '本地'}影子体检 | {report['episode']} | C={report['chunk_length']} stride={report['stride']} | {n} 帧"
    )
    versions = sorted({(f["mode"], f["step"]) for f in report["frames"] if "step" in f})
    if versions:
        print("策略版本 " + " / ".join(f"{mode}@{step}" for mode, step in versions))
    if ws:
        print("归一化残差不可测 (服务只返回护栏后动作)")
    else:
        limit = report["frames"][0]["residual_limit"]
        print(
            f"归一化残差 max_abs_diff={report['max_abs_diff']}  最大 L2={report['max_residual_l2']:.7g}  上限={limit}"
        )
    print(
        f"有限 (50, 7) 输出 {report['valid_outputs']}/{n}  夹爪范围 {report['gripper_range']}  异常 {report['errors']}"
    )
    if report["gripper_clipped"] is not None:
        print(f"夹爪限幅 {report['gripper_clipped']} 个预测点 (含未执行的尾段)")
    for key, label in (("rmse", "输出"), ("proposal_rmse", "护栏前")):
        r = report[key]
        if r:
            print(
                f"{label} RMSE  位置 {r['position_mm']:.5f} mm  旋转 {r['rotation_rad']:.6g} rad  夹爪 {r['gripper']:.6g}"
            )
    print(f"护栏拦截 {report['intercepted']}/{n}  原因 {report['guard_reasons']}  安全回退 {report['safe_fallbacks']}")
    latency = report["latency_ms"]
    steady = latency["steady"]
    print(
        f"{'RTT' if ws else '前向'}首帧 {latency['first']:.3f} ms  稳态 p50/p95/max "
        + (f"{steady['p50']:.3f}/{steady['p95']:.3f}/{steady['max']:.3f} ms" if steady else "样本不足")
    )


def run(args):
    if args.out_json:
        check_disk(args.out_json.parent)
        if args.out_json.exists():
            raise FileExistsError(args.out_json)
    box = tuple(zip(args.workspace[::2], args.workspace[1::2], strict=True)) if args.workspace else None
    safety = SafetyConfig(workspace=box)
    guard = UR10eSafetyGuard(safety)
    path = None if args.mock else episode_path(args.dataset_root, args.episode_index)
    source = recorded(path) if path else synthetic(args.chunk_length + (args.max_frames - 1) * args.stride)
    model = RemoteShadow(args) if args.ws_host or args.ws_port else LocalShadow(args, safety)
    try:
        frames = [
            evaluate(model, guard, t, obs, truth)
            for t, obs, truth in windows(source, args.chunk_length, args.stride, args.max_frames)
        ]
        report = summarize(args, model, frames, path)
    finally:
        model.close()
        source.close()
    display(report)
    if args.out_json:
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
        check_disk(args.out_json.parent)
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("x", encoding="utf-8") as stream:
            stream.write(payload + "\n")
    return int(report["status"] == "FAIL")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--mock", action="store_true")
    source.add_argument("--dataset-root", type=Path)
    p.add_argument("--episode-index", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=10)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--chunk-length", type=int, choices=(10, 20), default=10)
    p.add_argument("--rlt-dir", type=Path)
    p.add_argument("--vla-dir", type=Path)
    p.add_argument("--actor-path", type=Path, help="固定一个可信的 actor_latest.pt 快照")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ws-host")
    p.add_argument("--ws-port", type=int)
    p.add_argument("--workspace", type=float, nargs=6, metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"))
    p.add_argument("--out-json", type=Path)
    args = p.parse_args(argv)
    if args.episode_index < 0 or min(args.max_frames, args.stride) < 1:
        p.error("回合索引必须非负。帧数和步长必须为正")
    if args.ws_port is not None and not 1 <= args.ws_port <= 65535:
        p.error("无效端口")
    if args.ws_host or args.ws_port:
        if args.actor_path or args.rlt_dir or args.vla_dir:
            p.error("WebSocket 模式不加载本地权重")
    elif not args.mock and not (args.rlt_dir and args.vla_dir):
        p.error("本地回放需要 --rlt-dir 和 --vla-dir")
    if args.mock and (args.rlt_dir or args.vla_dir or args.device != "cpu"):
        p.error("--mock 使用合成观测和 CPU")
    try:
        return run(args)
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__} {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
