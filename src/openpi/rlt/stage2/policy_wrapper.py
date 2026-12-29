"""OpenPI inference plus explicit, acknowledged rollout uploads from the Stage 2 client."""

import copy
from dataclasses import asdict
import logging
import os
from pathlib import Path

import numpy as np
from openpi_client.base_policy import BasePolicy
import torch

from openpi.rlt.stage2.buffer import EpisodeTransitionBuilder
from openpi.rlt.stage2.buffer import Observation
from openpi.rlt.stage2.buffer import with_pending
from openpi.rlt.stage2.config import RTC_LEAD
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.networks import Stage2Actor
from openpi.rlt.stage2.safety import SafetyAbortError
from openpi.rlt.stage2.safety import UR10eSafetyGuard
from openpi.rlt.stage2.safety import bound_gripper

DEFAULT = Stage2Config()


class RLTStage2Policy(BasePolicy):
    def __init__(
        self,
        runtime,
        c=DEFAULT,
        *,
        actor_path=None,
        mode="vla_only",
        journal=None,
        learner=None,
        auto=False,
        exploration=False,
        monitor=None,
    ):
        self.runtime, self.c = runtime, c
        self.monitor = monitor
        self.device = runtime.device
        # Loading an inference copy must not advance the learner's restored CPU RNG.
        with torch.random.fork_rng(devices=[]):
            self.actor = Stage2Actor(c).to(self.device).eval()
        self.guard = UR10eSafetyGuard(c.safety)
        self.mode = mode
        self.journal, self.learner = journal, learner
        self.auto, self.exploration = auto, exploration
        self.actor_path = Path(actor_path) if actor_path else None
        self.version = None
        self.step = 0
        runtime.assert_all_frozen()
        if c.actor_mode == "zero_init_residual":
            ref = torch.ones(1, c.chunk_length, 7, device=self.device)
            if not torch.equal(self.actor(torch.zeros(1, c.z_rl_dim, device=self.device), ref[:, 0], ref), ref):
                raise RuntimeError("nonzero initial residual")

    @property
    def metadata(self):
        return {
            "action_horizon": 50,
            "execution_horizon": self.c.chunk_length,
            "rtc": self.c.rtc,
            "rtc_mode": "v2",
            "rlt_rtc_lead": RTC_LEAD if self.c.rtc and self.journal is not None else None,
            "rtc_denoise_steps": self.c.denoise_steps,
            "rtc_training_max_delay": 15,
            "training": self.journal is not None,
            "stride": self.c.subsample_stride,
            "identity": self.runtime.identity,
        }

    def reload(self, *, trusted_checkpoint=False):
        if not self.actor_path or not self.actor_path.exists():
            return False
        with self.actor_path.open("rb") as f:
            stat = os.fstat(f.fileno())
            version = stat.st_ino, stat.st_mtime_ns
            if version == self.version:
                return False
            s = torch.load(f, map_location="cpu", weights_only=not trusted_checkpoint)
        expected = asdict(self.c)
        if self.journal is None:
            # Evaluation may opt into RTC or tighter physical limits after training.
            for key in ("rtc", "safety", "exploration_std"):
                expected[key] = s["config"][key]
        if s["identity"] != self.runtime.identity or s["config"] != expected:
            raise ValueError("actor contract/config mismatch")
        new = copy.deepcopy(self.actor)
        new.load_state_dict(s["actor"])
        if any(not torch.isfinite(p).all() for p in new.parameters()):
            raise ValueError("invalid actor weights")
        self.actor = new.to(self.device).eval()
        self.step, self.version = s["step"], version
        if self.auto:
            self.mode = "rlt_actor"
        return True

    def commit_episode(self, packet):
        if self.journal is None or packet["identity"] != self.runtime.identity:
            raise ValueError("training disabled or wrong rollout identity")
        obs = []
        actions = []
        sources = []
        queues = []
        c = self.c.chunk_length
        for block in packet["blocks"]:
            decision = block["decision"]
            source = block["source"]
            if source not in ("human", "warmup", "online"):
                raise ValueError("bad source")
            executed = self.runtime.normalize_actions(block["executed"])
            if executed.shape != (c, 7):
                raise ValueError("unconfirmed or partial action block")
            if self.c.rtc:
                # The actor selected the suffix at prefetch time. Check both the model's
                # committed prefix and the driver's acknowledged offset before recording it.
                delay = block.get("offset", 0 if source == "human" else None)
                decision = dict(decision)
                if (
                    type(delay) is not int or delay not in (0, RTC_LEAD)
                    or decision.pop("prefix_delay", None) != delay
                    or np.shape(decision["reference"]) != (50, 7)
                    or (delay and (not actions or source == "human" or sources[-1] == "human"))
                    or (not delay and actions and source != "human" and sources[-1] != "human")
                    or block["update_step"] != self.step
                ):
                    raise ValueError("Inconsistent RTC decision, policy version or handoff")
                pending = np.zeros((RTC_LEAD, 8), np.float32)
                if delay:
                    if not np.allclose(decision["reference"][:delay], actions[-delay:], rtol=0, atol=1e-4):
                        raise ValueError("RTC prefix differs from the preceding executed tail")
                    pending[:, :7] = actions[-delay:]
                    pending[:, 7] = 1
                queues.append(pending)
                decision["reference"] = decision["reference"][delay : delay + c]
            actions.extend(executed)
            sources.extend([source] * c)
            obs.append(Observation(**decision))
            frames = block["intermediate"]
            if len(frames) != c - 1 or (self.c.rtc and any(f is not None for f in frames)):
                raise ValueError("invalid intermediate observations")
            for i, frame in enumerate(frames, 1):
                obs.append(
                    self.runtime.extract_token_and_ref_actions(frame)
                    if frame is not None and i % self.c.subsample_stride == 0
                    else None
                )
        obs.append(self.runtime.extract_token_and_ref_actions(packet["final"]))
        rows = EpisodeTransitionBuilder(self.c).build(obs, actions, sources, packet["success"])
        if self.c.rtc:
            rows = with_pending(rows, queues, c)
        self.journal.append(rows)
        if self.monitor:
            try:
                mixed = any(b.get("update_step", self.step) != self.step for b in packet["blocks"])
                self.monitor.episode(self.step, packet["success"], "human" in sources, mixed=mixed)
            except Exception:
                logging.exception("Skipping episode telemetry")
        if rows and self.learner is not None:
            self.learner.sync()
        return {"transitions": len(rows)}

    @torch.no_grad()
    def predict(self, obs):
        self.reload()
        if self.mode not in ("vla_only", "rlt_actor"):
            raise ValueError(self.mode)
        info = self.runtime.extract_token_and_ref_actions(obs)
        if not all(np.isfinite(x).all() for x in (info.z, info.state, info.reference)) or info.reference.shape != (
            50,
            7,
        ):
            raise ValueError("invalid VLA result")
        ref = info.reference
        proposal = ref.copy()
        active = self.mode == "rlt_actor" and not obs.get("vla_only", False)
        start = int(obs.get("prefix_delay", 0))
        stop = start + self.c.chunk_length

        def tensor(x):
            return torch.tensor(x, device=self.device, dtype=torch.float32)[None]

        if active:
            anchor = tensor(ref[start:stop])
            noise = torch.randn_like(anchor) * self.c.exploration_std if self.exploration and self.step else None
            proposal[start:stop] = self.actor(tensor(info.z), tensor(info.state), anchor, noise=noise)[0].cpu().numpy()
            # Fade the boundary correction into the unused VLA tail.
            proposal[stop:] += np.linspace(1, 0, len(ref) - stop)[:, None] * (proposal[stop - 1] - ref[stop - 1])
        phys = self.runtime.unnormalize_actions
        raw, baseline = phys(proposal), phys(ref)
        try:
            # The measured state remains the model and replay input. During prefetch
            # it trails the last servo command, which precedes the six pending targets.
            origin = obs["state"]
            if "rtc_last_command" in obs:
                if not (self.c.rtc and self.journal is not None and obs.get("record") and start == RTC_LEAD):
                    raise ValueError("Unexpected RTC command feedback")
                last = np.asarray(obs["rtc_last_command"])
                if last.shape != (7,) or not np.isfinite(last).all():
                    raise ValueError("Invalid RTC last command")
                tracking = self.guard.reason(last[None], origin, last[None])
                if tracking:
                    raise SafetyAbortError(f"tracking {tracking}")
                origin = last
            actions, reason = self.guard.enforce(
                raw,
                origin,
                baseline,
                residual=proposal - ref if self.c.actor_mode == "zero_init_residual" else None,
                limit=self.c.residual_limit,
            )
        except SafetyAbortError as exc:
            if self.monitor:
                self._observe(obs, info, start, baseline, raw, None, str(exc))
            raise
        # Preserve the proposal for diagnostics and apply the same grip saturation as the capture backend.
        commands = bound_gripper(actions)
        if self.monitor:
            self._observe(obs, info, start, baseline, raw, commands, reason)
        result = {
            "actions": commands,
            "gripper_clipped": int(np.count_nonzero(commands[:, 6] != actions[:, 6])),
            "fallback": reason,
            "step": self.step,
            "mode": "rlt_actor" if active else "vla_only",
        }
        if obs.get("record"):
            if self.journal is None or (start and (not self.c.rtc or start != RTC_LEAD)):
                raise ValueError("Recording requires a journal and a matching training schedule")
            result["decision"] = asdict(info)
            if self.c.rtc:
                result["decision"]["prefix_delay"] = start
        return result

    def _observe(self, *args):
        try:
            self.monitor.observe(self.step, *args)
        except Exception:
            logging.exception("Skipping prediction telemetry")

    def infer(self, obs):
        if "checkpoint" in obs and self.journal is not None:
            if self.learner is not None:
                self.learner.checkpoint()
            else:
                self.journal.request_checkpoint()
            return {"checkpoint_requested": True}
        if "episode" in obs:
            return self.commit_episode(obs["episode"])
        try:
            return self.predict(obs)
        except SafetyAbortError as exc:
            if not (self.c.rtc and self.journal is not None and obs.get("record") and obs.get("rtc_rollout")):
                raise
            # No trajectory in this response. The rollout stops and discards the
            # incomplete episode, but the socket can be used after operator reset.
            return {"rtc_abort": str(exc)}
