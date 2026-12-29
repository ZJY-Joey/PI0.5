"""Read-only Stage 2 telemetry. Policy callers only enqueue owned data.

The consumer owns aggregation, CPU probe evaluation and the append-only journal.
Each websocket has a separate bounded outbox. Neither network nor disk is
accessed from predict(), including when no browser is attached.
"""

# ruff: noqa: PLC0415 -- replay must work without importing Torch or the learner.
import asyncio
from collections import deque
import contextlib
import json
import logging
import math
from pathlib import Path
import shlex
import threading
import time

import numpy as np

from openpi.rlt.stage2.safety import bound_gripper
from openpi.rlt.stage2.safety import quaternion

LOG = logging.getLogger(__name__)
HTML = Path(__file__).with_name("web") / "dashboard.html"


def encode(event):
    return json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def read_events(path):
    """A concurrent writer may not have completed its last line yet."""
    with Path(path).open("rb") as stream:
        for line in stream:
            try:
                yield json.loads(line)
            except (ValueError, UnicodeError):
                if line.endswith(b"\n"):
                    LOG.warning("Skipping damaged telemetry record at byte %s", stream.tell())


def angle(a, b):
    dots = (quaternion(a[:, 3:6]) * quaternion(b[:, 3:6])).sum(1)
    return 2 * np.arccos(np.minimum(1, np.abs(dots)))


def motion(state, vla, raw, final, guard=None, **extra):
    """Physical (metres, rotation vector in radians, grip) command chunk."""
    vla, raw, final = [np.asarray(a, dtype=float) for a in (vla, raw, final)]
    delta = final - vla

    def peak(a):
        poses = np.vstack((state, a))
        return [
            float(1000 * np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).max()),
            float(angle(poses[:-1], poses[1:]).max()),
        ]

    return dict(
        state=np.asarray(state).tolist(),
        a_vla=vla.tolist(),
        a_raw=raw.tolist(),
        a_exec=final.tolist(),
        guard=guard,
        before=peak(raw),
        after=peak(final),
        delta=delta.tolist(),
        mm=float(1000 * np.linalg.norm(delta[:, :3], axis=1).mean()),
        deg=float(np.degrees(angle(final, vla)).mean()),
        rot_deg=float(np.degrees(angle(final, vla)[0])),
        **extra,
    )


class Leaderboard:
    """Index by training step. Do not credit interventions as autonomous wins."""

    def __init__(self):
        self.rows = {}
        self.window = deque(maxlen=20)
        self.episodes = 0

    def add(self, event):
        step = event["update_step"]
        row = self.rows.setdefault(
            step,
            {
                "version": f"v{len(self.rows)}",
                "update_step": step,
                "path": None,
                "command": None,
                "episodes": 0,
                "assisted": 0,
                "wins": 0,
                "success_rate": None,
                "guard_pct": None,
                "critic": None,
                "actor": None,
                "q": None,
                "mm": None,
                "deg": None,
                "stability": None,
                "counts": {},
                "squares": 0,
            },
        )
        event["version"] = row["version"]

        def mean(key, value):
            if value is None:
                return
            n = row["counts"][key] = row["counts"].get(key, 0) + 1
            prev = row[key] or 0
            row[key] = prev + (value - prev) / n
            if key == "critic":
                row["squares"] += (value - prev) * (value - row[key])
                row["stability"] = math.sqrt(max(0, row["squares"] / n))

        kind = event["type"]
        if kind == "version":
            row.update(path=event["path"], command=event.get("command"))
        elif kind == "step":
            for key in ("mm", "deg"):
                mean(key, event[key])
            mean("guard_pct", 100 * bool(event["guard"]))
            event.update(guard_pct=row["guard_pct"], episode=self.episodes + 1)
        elif kind == "update":
            mean("critic", (event["critic1"] + event["critic2"]) / 2)
            mean("actor", event.get("actor_loss"))
            mean("q", (event["q1"] + event["q2"]) / 2)
        elif kind == "episode":
            self.episodes += 1
            row["episodes"] += 1
            if event["intervention"] or event.get("mixed"):
                row["assisted"] += 1
            else:
                row["wins"] += int(event["success"])
                row["success_rate"] = row["wins"] / (row["episodes"] - row["assisted"])
                self.window.append(int(event["success"]))
            event.update(episode=self.episodes, rolling=sum(self.window) / len(self.window) if self.window else None)

    def snapshot(self):
        def rank(r):
            return tuple(
                (r[k] * s if r[k] is not None else -math.inf)
                for k, s in (("success_rate", 1), ("q", 1), ("guard_pct", -1), ("stability", -1))
            )

        ranked = sorted(self.rows.values(), key=rank, reverse=True)
        best = next((r["version"] for r in ranked if r["success_rate"] is not None and r["path"]), None)
        return {
            "type": "leaderboard",
            "best": best,
            "rows": [{k: v for k, v in r.items() if k not in ("counts", "squares")} for r in ranked],
        }


class VizServer:
    def __init__(self, host="127.0.0.1", port=8090, log=None, *, capacity=4096, replay=None, mode="live"):
        self.host, self.port, self.log = host, port, Path(log) if log else None
        self.replay, self.mode = replay, mode
        self.pending = deque(maxlen=capacity)
        self.history = deque(maxlen=4096)
        self.probes = {}
        self.board = Leaderboard()
        self.clients = set()
        self.ready, self.stop = threading.Event(), threading.Event()
        self.error = None
        self.dropped = 0

    def publish(self, event):
        # deque(maxlen) has atomic append/popleft and never waits for room.
        if len(self.pending) == self.pending.maxlen:
            self.dropped += 1
        self.pending.append(event)

    def publish_step(self, **data):
        self.publish(dict(type="step", **data))

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True, name="stage2-viz")
        self.thread.start()
        if not self.ready.wait(5):
            self.stop.set()
            raise TimeoutError("viz startup")
        if self.error:
            raise self.error
        return self

    def close(self):
        self.stop.set()
        self.thread.join(timeout=5)

    def _run(self):
        try:
            asyncio.run(self._serve())
        except Exception as exc:
            self.error = exc
            LOG.exception("viz stopped")
        finally:
            self.ready.set()

    async def _client(self, ws):
        from websockets.exceptions import ConnectionClosed

        outbox = asyncio.Queue(maxsize=256)
        self.clients.add(outbox)
        try:
            # Snapshot before yielding. Subsequent events only go through the outbox.
            backlog = (
                self.replay
                if self.replay is not None
                else [*self.history, *self.probes.values(), encode(self.board.snapshot())]
            )
            await ws.send(encode({"type": "hello", "mode": self.mode}))
            for i, line in enumerate(backlog):
                await ws.send(line)
                if i % 64 == 0:
                    await asyncio.sleep(0)
            await ws.send(encode({"type": "ready"}))
            while not self.stop.is_set() and ws.close_code is None:
                with contextlib.suppress(TimeoutError):
                    await ws.send(await asyncio.wait_for(outbox.get(), 0.25))
        except ConnectionClosed:
            pass
        finally:
            self.clients.discard(outbox)

    async def _serve(self):
        from websockets.asyncio.server import serve

        page = HTML.read_text()

        def http(conn, request):
            if request.path == "/ws":
                origin = request.headers.get("Origin")
                if not origin or origin in {
                    f"{scheme}://{request.headers.get('Host')}" for scheme in ("http", "https")
                }:
                    return None
                return conn.respond(403, "origin")
            if request.path != "/":
                return conn.respond(404, "missing")
            response = conn.respond(200, page)
            del response.headers["Content-Type"]
            response.headers["Content-Type"] = "text/html; charset=utf-8"
            return response

        async with serve(
            self._client, self.host, self.port, process_request=http, close_timeout=0.5, compression=None
        ) as server:
            self.port = server.sockets[0].getsockname()[1]
            self.ready.set()
            with contextlib.ExitStack() as stack:
                writer = None
                if self.log:
                    try:
                        self.log.parent.mkdir(parents=True, exist_ok=True)
                        if self.log.exists():
                            for e in read_events(self.log):
                                if e["type"] != "leaderboard":
                                    self.board.add(e)
                                    self._remember(e, encode(e))
                        # Keep any partial final record isolated after an interrupted run.
                        if self.log.exists() and self.log.stat().st_size:
                            with self.log.open("rb") as previous:
                                previous.seek(-1, 2)
                                needs_newline = previous.read() != b"\n"
                        else:
                            needs_newline = False
                        writer = stack.enter_context(self.log.open("a", buffering=1))
                        if needs_newline:
                            writer.write("\n")
                    except Exception:
                        LOG.exception("viz log unavailable")
                while not self.stop.is_set() or self.pending:
                    dirty = False
                    for _ in range(128):
                        if not self.pending:
                            break
                        item = self.pending.popleft()
                        try:
                            events = await asyncio.to_thread(item) if callable(item) else [item]
                            for e in events:
                                e.setdefault("time", time.time())
                                self.board.add(e)
                                line = encode(e)
                                self._remember(e, line)
                                self._send(line)
                                if writer:
                                    try:
                                        writer.write(line + "\n")
                                    except OSError:
                                        LOG.exception("viz log disabled")
                                        writer = None
                                dirty = True
                        except Exception:
                            LOG.exception("skip malformed telemetry")
                    if dirty:
                        self._send(encode(dict(self.board.snapshot(), dropped=self.dropped)))
                    await asyncio.sleep(0 if self.pending else 0.012)

    def _remember(self, event, line):
        if event["type"] == "probe_diff":
            self.probes[event["version"]] = line
        else:
            self.history.append(line)

    def _send(self, line):
        for queue in self.clients:
            if queue.full():
                queue.get_nowait()
            queue.put_nowait(line)


def playback(events):
    board = Leaderboard()
    for event in events:
        if event["type"] != "leaderboard":
            board.add(event)
            yield encode(event)
    yield encode(board.snapshot())


def weight_path(run_dir, step):
    return Path(run_dir) / "viz_weights" / f"actor_{step:09d}.pt"


def archive(learner):
    """Called only at learner export boundaries, never from a rollout."""
    import torch

    from openpi.rlt.stage2.config import atomic_file

    path = weight_path(learner.run_dir, learner.global_step)
    if not path.exists():
        with atomic_file(path) as f:
            torch.save(dict(learner.snapshot(), critic=learner.critic.state_dict(), updates=learner.viz_updates), f)
    learner.viz_updates = []
    if learner.monitor:
        learner.monitor.exported(learner.global_step)


def rollback_args(args):
    command = ["python", "scripts/rlt_stage2_actor.py", "--mode", "serve"]
    for key in (
        "run_dir",
        "rlt_dir",
        "vla_dir",
        "device",
        "chunk_length",
        "residual_limit",
        "actor_mode",
        "input_fusion",
        "sampling_strategy",
        "bc_weight",
        "min_warmup_episodes",
        "exploration_std",
        "host",
        "port",
    ):
        command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
    if args.workspace:
        command.extend(["--workspace", *map(str, args.workspace)])
    if args.abort:
        command.append("--abort")
    return command


class Monitor:
    """Probe state is accessed sequentially by the single event consumer."""

    def __init__(self, server, runtime, c, run_dir, command, *, weights=None):
        self.server, self.c, self.run_dir, self.command = server, c, Path(run_dir), command
        self.phys = runtime.unnormalize_actions
        self.identity = runtime.identity
        self.weights = weights
        self.probe_path = self.run_dir / "viz_weights" / "probe.npz"
        self.probe = self.last = self.active = None

    def exported(self, step):
        self.server.publish(lambda: self._version(step) if step != self.active else [])

    def update(self, step, metrics):
        self.server.publish(dict(type="update", update_step=step, **metrics))

    def episode(self, step, success, intervention, *, mixed=False):
        self.server.publish(
            {
                "type": "episode",
                "update_step": step,
                "success": bool(success),
                "intervention": intervention,
                "mixed": mixed,
            }
        )

    def observe(self, step, obs, info, start, ref, raw, actions, reason):
        # Retain only small arrays. Never queue camera images or live models.
        state = np.array(obs["state"], copy=True)
        joints = obs.get("joints", obs.get("joint_positions"))
        last_command = obs.get("rtc_last_command")
        keyframe = obs.get("record") and not obs.get("vla_only") and not start
        stamp = time.time()

        def generate():
            events = []
            if self.probe is None and keyframe:
                from openpi.rlt.stage2.config import atomic_file

                if self.probe_path.exists():
                    with np.load(self.probe_path, allow_pickle=False) as saved:
                        self.probe = dict(saved)
                else:
                    self.probe = {"state": state, "z": info.z, "normalized": info.state, "reference": info.reference}
                    try:
                        with atomic_file(self.probe_path) as f:
                            np.savez(f, **self.probe)
                    except OSError:
                        LOG.exception("keeping probe in memory")
                self.active = None
            if step != self.active:
                events.extend(self._version(step))
            chunk = slice(start, start + self.c.chunk_length)
            final = actions if actions is not None else np.tile(state, (len(raw), 1))
            safe_raw = raw if np.isfinite(raw).all() else ref
            current = motion(
                state,
                ref[chunk],
                safe_raw[chunk],
                final[chunk],
                reason,
                aborted=actions is None,
                type="step",
                time=stamp,
                update_step=step,
                workspace=self.c.safety.workspace,
                limits=[1000 * self.c.safety.max_step_m, self.c.safety.max_step_rad],
                joints=np.asarray(joints).tolist() if joints is not None else None,
            )
            if reason or last_command is not None:
                # The visible chunk skips the committed prefix. Compute peaks on
                # the full command timeline and report measured lag separately.
                origin = state if last_command is None else np.asarray(last_command)
                full = motion(origin, ref, safe_raw, final, reason)
                current.update(before=full["before"], after=full["after"] if actions is not None else [0.0, 0.0])
                if last_command is not None:
                    current.update(
                        rtc_last_command=origin.tolist(),
                        prefix_delay=start,
                        tracking_mm=float(1000 * np.linalg.norm(state[:3] - origin[:3])),
                        tracking_rad=float(angle(state[None], origin[None])[0]),
                    )
            events.append(current)
            return events

        self.server.publish(generate)

    def _version(self, step):
        import torch

        path = self.weights or weight_path(self.run_dir, step)
        available = path.is_file()
        args = ["--actor-weights", str(path)] if step else []
        command = shlex.join(self.command + args) if available and step else None
        if not step and not self.weights:
            command = shlex.join(["vla_only" if x == "serve" else x for x in self.command])
        events = [
            {
                "type": "version",
                "update_step": step,
                "path": str(path) if available else ("VLA" if not step else None),
                "command": command,
            }
        ]
        self.active = step
        existing = self.server.board.rows.get(step, {})
        if existing.get("version") in self.server.probes:
            self.last = json.loads(self.server.probes[existing["version"]])["new"]
            return events
        if not available or self.weights:
            return events
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["step"] != step or saved["identity"] != self.identity:
            raise ValueError("viz snapshot mismatch")
        if self.server.board.rows.get(step, {}).get("critic") is None:
            events.extend(dict(type="update", update_step=step, **u) for u in saved["updates"])
        if self.probe is None and self.probe_path.exists():
            with np.load(self.probe_path, allow_pickle=False) as saved_probe:
                self.probe = dict(saved_probe)
        if self.probe is not None:
            if self.last is None and self.server.probes:
                self.last = json.loads(next(reversed(self.server.probes.values())))["new"]
            new = self._forward(saved)
            prev = self.last or new
            events.append(
                {
                    "type": "probe_diff",
                    "update_step": step,
                    "probe": 1,
                    "prev": prev,
                    "new": new,
                    "delta_prev": prev["actor_delta"],
                    "delta_new": new["actor_delta"],
                    "q_prev": prev["q"],
                    "q_new": new["q"],
                    "q_change": new["q"] - prev["q"],
                }
            )
            self.last = new
        return events

    def _forward(self, saved):
        import torch

        from openpi.rlt.stage2.networks import Stage2Actor
        from openpi.rlt.stage2.networks import TwinQCritic
        from openpi.rlt.stage2.safety import UR10eSafetyGuard

        p = self.probe
        c = self.c
        # Meta construction avoids consuming the learner's CPU RNG.
        with torch.inference_mode(), torch.device("meta"):
            actor = Stage2Actor(c).eval()
            critic = TwinQCritic(c).eval()
        with torch.inference_mode():
            actor.load_state_dict(saved["actor"], assign=True)
            critic.load_state_dict(saved["critic"], assign=True)
            z, state, ref = [
                torch.tensor(p[key], dtype=torch.float32, device="cpu")[None]
                for key in ("z", "normalized", "reference")
            ]
            n = c.chunk_length
            a = actor(z, state, ref[:, :n]) if saved["step"] else ref[:, :n]
            q = critic(z, state, a).mean().item()
            proposal = p["reference"].copy()
            proposal[:n] = a[0].numpy()
            proposal[n:] += np.linspace(1, 0, len(proposal) - n)[:, None] * (proposal[n - 1] - p["reference"][n - 1])
            raw, vla = self.phys(proposal), self.phys(p["reference"])
            guard = UR10eSafetyGuard(c.safety)
            reason = guard.reason(
                raw,
                p["state"],
                vla,
                residual=proposal - p["reference"] if c.actor_mode == "zero_init_residual" else None,
                limit=c.residual_limit,
            )
            abort = reason and (c.safety.violation == "abort" or guard.reason(vla, p["state"], vla))
            final = np.tile(p["state"], (n, 1)) if abort else bound_gripper((vla if reason else raw)[:n])
            result = motion(
                p["state"],
                vla[:n],
                raw[:n],
                final,
                reason,
                q=q,
                update_step=saved["step"],
                workspace=c.safety.workspace,
                limits=[1000 * c.safety.max_step_m, c.safety.max_step_rad],
                aborted=bool(abort),
            )
            result["actor_delta"] = (raw[:n] - vla[:n]).tolist()
            return result
