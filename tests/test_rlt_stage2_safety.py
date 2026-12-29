"""Offline regression tests for the Stage 2 policy, shadow replay and TCP boundary."""

from dataclasses import replace
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from examples.ur10e_basket import manual_chunk_ur10e as robot
from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.env_interface import BackendChunkEnv
from openpi.rlt.stage2.safety import SafetyAbortError
from openpi.rlt.stage2.safety import UR10eSafetyGuard
from scripts import shadow_test_rlt_stage2 as shadow


@pytest.mark.parametrize(("axis", "limit", "reason"), [(0, SafetyConfig().max_step_m, "translation"), (4, SafetyConfig().max_step_rad, "rotation")])
@pytest.mark.parametrize("index", [0, 9, 49])
def test_recap5_step_limits(axis, limit, reason, index):
    guard = UR10eSafetyGuard()
    state = np.zeros(7)
    ref = np.zeros((50, 7))
    actions = ref.copy()
    actions[index:, axis] = limit
    assert guard.reason(actions, state, ref) is None
    actions[index:, axis] += 1e-6
    fallback, why = guard.enforce(actions, state, ref)
    assert why == reason
    np.testing.assert_array_equal(fallback, ref)
    with pytest.raises(SafetyAbortError, match=reason):
        guard.enforce(actions, state, actions)


def test_combined_translation_and_stricter_config():
    defaults = SafetyConfig()
    for config in (replace(defaults, max_step_m=0.031), replace(defaults, max_step_rad=0.081)):
        with pytest.raises(ValueError, match="limits"):
            UR10eSafetyGuard(config)
    state = np.zeros(7)
    actions = np.zeros((10, 7))
    actions[0, :2] = [0.022, 0.022]
    assert UR10eSafetyGuard().reason(actions, state, actions) == "translation"
    actions[0, :2] = [0.012, 0]
    strict = UR10eSafetyGuard(replace(defaults, max_step_m=0.005))
    assert strict.reason(actions, state, actions) == "translation"


def test_gripper_saturation_preserves_raw_proposal_and_pose(monkeypatch):
    def physical_actions(values):
        raw = values / 100
        raw[:5, 6] = 1.02
        raw[5:10, 6] = -1.03
        return raw

    monkeypatch.setattr(shadow.SyntheticRuntime, "unnormalize_actions", staticmethod(physical_actions))
    args = SimpleNamespace(mock=True, chunk_length=10, actor_path=None)
    shadow_model = shadow.LocalShadow(args, SafetyConfig())
    try:
        state = np.zeros(7, np.float32)
        row = shadow.evaluate(shadow_model, UR10eSafetyGuard(), 0, {"state": state}, np.zeros((10, 7)))
        _, raw, sent, _ = shadow_model.snapshot
        assert row["status"] == "PASS"
        assert row["gripper_clipped"] == 10
        assert row["raw_gripper_range"] == pytest.approx([-1.03, 1.02])
        assert row["gripper_range"] == [-1, 1]
        np.testing.assert_array_equal(raw[:, :6], sent[:, :6])
        np.testing.assert_allclose((1 - sent[:, 6]) / 2, np.clip((1 - raw[:, 6]) / 2, 0, 1))
    finally:
        shadow_model.close()


@pytest.mark.parametrize(("axis", "value"), [(0, 0.031), (3, 0.081)])
def test_tcp_guard_before_submit(axis, value):
    env = object.__new__(BackendChunkEnv)
    env.robot = SimpleNamespace(offset_pose=lambda actions, offset: actions, validate_targets=robot.validate_targets)
    env.state = np.zeros(7)
    env.session = env.workspace = env.offset = None
    env.verify_offset = Mock()
    env.driver = Mock()
    env.driver.session = "test_session"
    env.driver.submit_rlt.return_value = 1
    env.driver.poll.side_effect = [
        {"session": env.driver.session, "seq": 1, "offset": 0, "kind": kind, "steps": 10}
        for kind in ("started", "complete")
    ]
    env.capture = time.monotonic()
    actions = np.zeros((10, 7))
    actions[:, axis] = value
    with pytest.raises(robot.TargetLimitError):
        env.execute(actions, Mock())
    env.driver.submit_rlt.assert_not_called()
    actions[:, [0, 3]] = [SafetyConfig().max_step_m - 0.001, SafetyConfig().max_step_rad - 0.001]
    env.capture = time.monotonic()
    sent, _ = env.execute(actions, Mock())
    env.driver.submit_rlt.assert_called_once()
    np.testing.assert_array_equal(sent, actions)
