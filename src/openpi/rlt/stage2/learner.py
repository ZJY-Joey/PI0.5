"""TD3+BC. Replay offsets refer to immutable journal episodes, never optimizer steps."""

import copy
from dataclasses import asdict
import hashlib
import json
import logging
import os
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn

from openpi.rlt.config import sha
from openpi.rlt.stage2.buffer import DualReplayBuffer
from openpi.rlt.stage2.buffer import TransitionJournal
from openpi.rlt.stage2.buffer import load_rows
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.config import atomic_file
from openpi.rlt.stage2.config import check_disk
from openpi.rlt.stage2.networks import Stage2Actor
from openpi.rlt.stage2.networks import TwinQCritic

DEFAULT = Stage2Config()


class TD3BCLearner:
    def __init__(self, c=DEFAULT, *, device="cpu", run_dir=None, identity="", demo_buffer=None):
        self.c, self.device, self.identity = c, device, identity
        self.actor = Stage2Actor(c).to(device)
        self.critic = TwinQCritic(c).to(device)
        self.target = copy.deepcopy(self.critic).eval().requires_grad_(requires_grad=False)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=c.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=c.critic_lr)
        self.global_step = self.actor_updates = self.episodes = 0
        self.buffer = DualReplayBuffer(c)
        self.demo_sha = sha(demo_buffer) if demo_buffer else None
        if demo_buffer:
            self.buffer.extend(load_rows(demo_buffer, identity), demo=True)
        self.run_dir = Path(run_dir) if run_dir else None
        self.journal = TransitionJournal(self.run_dir, identity) if run_dir else None
        self.discount = torch.tensor([c.gamma**k for k in range(c.chunk_length)], device=device)
        self.ready = False
        self.monitor = None
        self.viz_export = False
        self.viz_updates = []

    @torch.no_grad()
    def td_target(self, b):
        c = self.c
        ref = b["next_a_tilde"]
        noise = (torch.randn_like(ref) * c.target_noise_sigma).clamp(-c.target_noise_clip, c.target_noise_clip)
        self.actor.eval()
        act = self.actor(b["next_z"], b["next_state"], ref) + noise
        q = self.target(b["next_z"], b["next_state"], act, b.get("next_pending")).amin(1)
        reward = b["rewards"] @ self.discount
        if c.rtc:
            # Time between decisions is C + current delay - next delay.
            # A sparse terminal reward arrives only after the old prefix has executed.
            delay = b["pending"][:, :, -1].sum(1)
            next_delay = b["next_pending"][:, :, -1].sum(1)
            reward = c.gamma**delay * reward
            return reward + c.gamma ** (c.chunk_length + delay - next_delay) * (1 - b["done"]) * q
        return reward + c.gamma**c.chunk_length * (1 - b["done"]) * q

    def optimize(self, loss, net, opt):
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), self.c.grad_clip, error_if_nonfinite=True)
        opt.step()
        return loss.detach().item()

    def update(self):
        b = self.buffer.batch(self.device)
        y = self.td_target(b)
        inputs = b["z"], b["state"]
        q = self.critic(*inputs, b["action"], b.get("pending"))
        loss = (q - y[:, None]).square().mean()
        metrics = {"mse": self.optimize(loss, self.critic, self.critic_opt)}
        self.target.update_targets(self.critic, self.c.tau)
        self.global_step += 1
        if self.global_step % self.c.policy_delay == 0:
            self.actor.train()
            self.critic.requires_grad_(requires_grad=False)
            try:
                act = self.actor(*inputs, b["a_tilde"])
                anchor = (act - b["a_tilde"]).square().mean()
                loss = -self.critic(*inputs, act, b.get("pending")).amin(1).mean() + self.c.bc_weight * anchor
                metrics["actor_loss"] = self.optimize(loss, self.actor, self.actor_opt)
                self.actor_updates += 1
            finally:
                self.critic.requires_grad_(requires_grad=True)
        if self.viz_export:
            try:
                heads = q.detach()[:, :2]
                c1, c2 = (heads - y[:, None]).square().mean(0).tolist()
                q1, q2 = heads.mean(0).tolist()
                event = {
                    "step": self.global_step,
                    "critic1": c1,
                    "critic2": c2,
                    "q1": q1,
                    "q2": q2,
                    "target_q": y.mean().item(),
                    "actor_loss": metrics.get("actor_loss"),
                    "bc_loss": anchor.detach().item() if "actor_loss" in metrics else None,
                }
                self.viz_updates.append(event)
                if self.monitor:
                    self.monitor.update(self.buffer.total_online * self.c.utd_ratio, event)
            except Exception:
                logging.exception("Skipping telemetry update")
        return metrics

    def catch_up(self):
        while self.global_step < self.buffer.total_online * self.c.utd_ratio:
            yield self.update()

    def sync(self):
        # A restart may have a nonempty gradient budget even with no new shards.
        if self.ready and self.global_step < self.buffer.total_online * self.c.utd_ratio:
            for _ in self.catch_up():
                pass
            self.export()
        before = self.episodes
        for rows in self.journal.read(self.episodes):
            self.buffer.extend(rows)
            self.episodes += 1
            if self.buffer.demo_pool:
                self.ready = self.episodes >= self.c.min_warmup_episodes
            else:
                self.ready = self.episodes >= max(15, self.c.min_warmup_episodes) and self.buffer.total_online >= 400
            if self.ready:
                for _ in self.catch_up():
                    pass
                self.export()
            if self.episodes % self.c.checkpoint_every == 0:
                self.checkpoint()
        return self.episodes - before

    def snapshot(self):
        return {
            "config": asdict(self.c),
            "identity": self.identity,
            "step": self.global_step,
            "actor": self.actor.state_dict(),
        }

    def archive_version(self):
        try:
            from openpi.rlt.stage2.viz_server import archive  # noqa: PLC0415

            archive(self)
        except Exception:
            logging.exception("Skipping dashboard snapshot")
            self.viz_updates.clear()

    def export(self):
        if self.viz_export:
            self.archive_version()
        with atomic_file(self.run_dir / "actor_latest.pt") as f:
            torch.save(self.snapshot(), f)

    def journal_sha(self, count):
        entries = self.journal.entries()[:count]
        if len(entries) != count:
            raise ValueError("journal truncated")
        return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()

    def checkpoint(self):
        path = self.run_dir / "checkpoints"
        out = path / f"ckpt_ep{self.episodes:06d}.pt"
        state = dict(
            self.snapshot(),
            critic=self.critic.state_dict(),
            target=self.target.state_dict(),
            actor_opt=self.actor_opt.state_dict(),
            critic_opt=self.critic_opt.state_dict(),
            episodes=self.episodes,
            actor_updates=self.actor_updates,
            ready=self.ready,
            total=self.buffer.total_online,
            journal_sha=self.journal_sha(self.episodes),
            demo_sha=self.demo_sha,
            rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            numpy_rng=np.random.get_state(),
            device_rng=torch.cuda.get_rng_state(self.device) if torch.device(self.device).type == "cuda" else None,
        )
        with atomic_file(out) as f:
            torch.save(state, f)
        check_disk(path)
        tmp = path / ".latest.tmp"
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(out.name)
        os.replace(tmp, path / "latest.pt")
        for old in sorted(path.glob("ckpt_ep*.pt"))[:-3]:
            old.unlink()
        return out

    def resume(self, path):
        # Full snapshots include numpy RNG state. Load only trusted local checkpoints.
        s = torch.load(path, map_location="cpu", weights_only=False)
        if (
            s["config"] != asdict(self.c)
            or s["identity"] != self.identity
            or s["demo_sha"] != self.demo_sha
            or s["journal_sha"] != self.journal_sha(s["episodes"])
        ):
            raise ValueError("incompatible checkpoint or replay")
        if self.buffer.total_online:
            raise ValueError("resume into a fresh learner")
        for rows in self.journal.read(stop=s["episodes"]):
            self.buffer.extend(rows)
        if self.buffer.total_online != s["total"]:
            raise ValueError("replay count mismatch")
        for name in ("actor", "critic", "target", "actor_opt", "critic_opt"):
            getattr(self, name).load_state_dict(s[name])
        self.episodes, self.global_step, self.actor_updates, self.ready = (
            s["episodes"],
            s["step"],
            s["actor_updates"],
            s["ready"],
        )
        torch.set_rng_state(s["rng"])
        np.random.set_state(s["numpy_rng"])
        random.setstate(s["python_rng"])
        if s["device_rng"] is not None:
            torch.cuda.set_rng_state(s["device_rng"], self.device)
        if self.ready:
            self.export()
