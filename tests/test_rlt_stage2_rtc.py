"""Causal RTC decisions, replay and optimizer tests without a camera, ROS or CUDA."""

from dataclasses import replace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from openpi.rlt.stage2.buffer import Observation
from openpi.rlt.stage2.buffer import load_rows
from openpi.rlt.stage2.config import Stage2Config
from openpi.rlt.stage2.learner import TD3BCLearner
from openpi.rlt.stage2.policy_wrapper import RLTStage2Policy


class Runtime:
    identity = "slot"
    device = "cpu"

    def assert_all_frozen(self):
        pass

    def extract_token_and_ref_actions(self, obs):
        ref = np.tile(obs["state"], (50, 1))
        ref[:, 0] += np.arange(1, 51) * 0.0005
        if "prefix_delay" in obs:
            ref[: obs["prefix_delay"]] = obs["prefix_actions"]
        return Observation(np.zeros(32, np.float32), obs["state"], ref)

    def normalize_actions(self, x):
        return x

    def unnormalize_actions(self, x):
        return x


def prepare(root, *, count=10):
    c = replace(Stage2Config(), chunk_length=count, rtc=True, batch_size=4, z_rl_dim=32, mlp_hidden_dim=32)
    learner = TD3BCLearner(c, run_dir=root, identity="slot")
    policy = RLTStage2Policy(
        Runtime(),
        c,
        journal=learner.journal,
        learner=learner,
        auto=True,
        actor_path=root / "actor_latest.pt",
    )
    assert policy.metadata["rlt_rtc_lead"] == 6
    state = np.zeros(7, np.float32)
    blocks = []
    for delay in (0, 6, 6):
        request = {"state": state, "record": True}
        if delay:
            request.update(prefix_delay=delay, prefix_actions=blocks[-1]["executed"][-delay:])
        pred = policy.infer(request)
        actions = pred["actions"][delay : delay + count]
        state = actions[count - 7]
        blocks.append(
            {
                "decision": pred["decision"],
                "offset": delay,
                "executed": actions,
                "source": "warmup",
                "intermediate": [None] * (count - 1),
                "update_step": pred["step"],
            }
        )
    packet = {"identity": "slot", "success": True, "final": {"state": actions[-1]}, "blocks": blocks}
    return policy, learner, packet


@pytest.mark.parametrize("count", [10, 20])
def test_rtc_alignment_resume_and_evaluation(tmp_path, count):
    policy, learner, packet = prepare(tmp_path, count=count)
    assert policy.infer({"episode": packet})["transitions"] == 3
    rows = load_rows(tmp_path / "episode_0000000.npz", "slot")
    assert not rows[0].pending.any()
    assert not rows[-1].next_pending.any()
    np.testing.assert_allclose(rows[0].next_pending[:, :7], rows[0].action[-6:])
    np.testing.assert_allclose(rows[0].next_pending, rows[1].pending)
    np.testing.assert_allclose(rows[0].next_a_tilde, rows[1].action)
    for row in rows:
        np.testing.assert_allclose(row.action, row.a_tilde)
    assert rows[-1].done
    assert rows[-1].rewards[-1] == 1
    assert not learner.ready
    learner.update()
    assert np.isfinite(learner.update()["actor_loss"])
    assert learner.actor_updates == 1
    saved = learner.checkpoint()
    restored = TD3BCLearner(learner.c, run_dir=tmp_path, identity="slot")
    restored.resume(saved)
    assert restored.buffer.total_online == 3
    assert restored.actor_updates == 1
    np.testing.assert_allclose(restored.buffer.online_pool[1].pending, rows[1].pending)
    evaluation = RLTStage2Policy(Runtime(), learner.c, actor_path=saved, auto=True)
    assert evaluation.reload(trusted_checkpoint=True)
    pred = evaluation.infer({"state": rows[1].state, "prefix_delay": 6, "prefix_actions": rows[0].action[-6:]})
    assert pred["mode"] == "rlt_actor"
    assert "decision" not in pred
    np.testing.assert_allclose(pred["actions"][:6], rows[0].action[-6:])


@pytest.mark.parametrize("fault", ["prefix", "delay", "step", "first", "partial"])
def test_rtc_invalid_decision_never_journaled(tmp_path, fault):
    policy, learner, packet = prepare(tmp_path)
    one, two, _ = packet["blocks"]
    if fault == "prefix":
        two["decision"]["reference"][0, 0] += 0.03
    elif fault == "delay":
        two["offset"] = 5
    elif fault == "step":
        two["update_step"] += 1
    elif fault == "first":
        one["offset"] = 6
    elif fault == "partial":
        two["executed"] = two["executed"][:-1]
    with pytest.raises(ValueError, match="RTC|action block"):
        policy.infer({"episode": packet})
    assert not learner.journal.entries()


def test_rtc_td_target_elapsed_ticks(tmp_path):
    policy, learner, packet = prepare(tmp_path)
    policy.infer({"episode": packet})
    learner.buffer.sample = lambda: learner.buffer.online_pool
    batch = learner.buffer.batch("cpu")
    learner.target = Mock(return_value=torch.ones((3, 2)))
    y = learner.td_target(batch)
    gamma = learner.c.gamma
    # First decision to first prefetch: 4 ticks; steady state: 10; terminal reward at 6+10-1.
    torch.testing.assert_close(y, torch.tensor([gamma**4, gamma**10, gamma**15]))


def test_rtc_first_block_after_keyboard_handoff(tmp_path):
    policy, learner, packet = prepare(tmp_path)
    first, human, last = packet["blocks"]
    for block in (human, last):
        pred = policy.infer({"state": block["executed"][0], "record": True, "vla_only": True})
        block.update(decision=pred["decision"], offset=0)
    human.update(source="human")
    human.pop("offset")
    assert policy.infer({"episode": packet})["transitions"] == 3
    assert all(not r.pending.any() for r in learner.buffer.online_pool)


def test_delayed_servo_feedback_is_not_a_command_jump(tmp_path):
    policy, learner, _ = prepare(tmp_path)
    limit = policy.c.safety.max_step_m
    state = np.zeros(7, np.float32)
    last = state.copy()
    last[0] = 0.88 * limit
    prefix = np.tile(last, (6, 1))
    prefix[:, 0] += 0.16 * limit
    request = {
        "state": state,
        "prefix_actions": prefix,
        "prefix_delay": 6,
        "record": True,
        "rtc_rollout": True,
        "rtc_last_command": last,
    }
    # The measured pose remains the network input, even though the servo target leads it.
    result = policy.infer(request)
    np.testing.assert_array_equal(result["decision"]["state"], state)
    np.testing.assert_allclose(result["actions"][:6], prefix)
    assert result["actions"].shape == (50, 7)
    assert policy.infer(dict(request, rtc_last_command=last * 2)) == {"rtc_abort": "tracking translation"}
    assert policy.infer(dict(request, prefix_actions=prefix * 2)) == {"rtc_abort": "translation"}
    no_feedback = request.copy()
    del no_feedback["rtc_last_command"]
    assert policy.infer(no_feedback) == {"rtc_abort": "translation"}
    assert not learner.journal.entries()
