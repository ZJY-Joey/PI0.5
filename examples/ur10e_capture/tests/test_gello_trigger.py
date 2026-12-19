"""Offline checks for GELLO acquisition and the standalone trigger tool."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from ur_capture.gello_capture import GelloDeltas
from ur_capture.gello_capture import is_gripper_closed
from ur_capture.gello_capture import trigger_closure
from ur_capture.gello_capture import trigger_fraction
from ur_capture.gripper_trigger import closure
from ur_capture.gripper_trigger import trigger_released
from ur_capture.publish_gello import GelloPublisher


def test_gripper_and_trigger_use_the_same_state_boundary():
    assert not is_gripper_closed(25 / 255)
    assert is_gripper_closed(26 / 255)
    assert is_gripper_closed(0.10)
    assert is_gripper_closed(0.96) == is_gripper_closed(0.64)


def test_full_stroke_has_only_two_targets():
    # The 653-count stroke crosses 10% between ticks 2240 and 2239.
    assert trigger_fraction(2240) < 0.10 <= trigger_fraction(2239)
    for ticks in range(4096):
        assert trigger_closure(ticks) == (1.0 if ticks <= 2239 else 0.0)


def test_custom_calibration_includes_exact_threshold():
    for released, pressed in ((100, 1100), (1100, 100)):
        args = SimpleNamespace(released_ticks=released, pressed_ticks=pressed)
        direction = 1 if pressed > released else -1
        assert trigger_released(released, args)
        assert not trigger_released(released + 99 * direction, args)
        assert closure(released + 99 * direction, args) == 0.0
        assert closure(released + 100 * direction, args) == 1.0
        assert closure(pressed, args) == 1.0


def test_publisher_requires_release_before_following():
    publisher = SimpleNamespace(
        epoch=3,
        waiting_for_release=True,
        joint=None,
        deltas=GelloDeltas(),
        sample_seq=0,
        message_type=SimpleNamespace,
        publisher=MagicMock(),
    )
    for tick in (2240, 2305, 2239, 2240):
        GelloPublisher.publish(publisher, 10, [100] * 6 + [tick])
    frames = [call.args[0].data for call in publisher.publisher.publish.call_args_list]
    assert [frame[0] for frame in frames] == [-1, 3, 3, 3]
    assert [frame[9] for frame in frames] == [2240, 2305, 2239, 2240]
