"""Fixed-length RLT rollout on the existing RTC V2 scheduler. No learner calls during motion."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time

import numpy as np

from openpi.rlt.stage2.config import RTC_LEAD
from openpi.rlt.stage2.config import SafetyConfig
from openpi.rlt.stage2.safety import SafetyAbortError
from openpi.rlt.stage2.safety import UR10eSafetyGuard


class ObservationTimeout(RuntimeError):
    """Drop the incomplete episode and require an explicit new reset."""


def _submit(env, request, result, count, *, anchor, final):
    delay = request.get("prefix_delay", 0)
    actions = np.asarray(result["actions"])
    if actions.shape != (50, 7) or not np.isfinite(actions).all():
        raise ValueError("Invalid RTC horizon")
    commands = actions[delay : delay + count].copy()
    if delay:
        # Use the actual committed targets, never an approximation decoded by the model.
        prefix = request["prefix_actions"]
        if not np.allclose(actions[:delay], prefix, atol=1e-4, rtol=0):
            raise ValueError("Model changed the RTC prefix")
        # Check tracking and command increments separately. Only the suffix is submitted.
        path = np.vstack((request["rtc_last_command"], prefix, commands))
    else:
        path = commands
    reason = UR10eSafetyGuard().reason(path, request["state"], path)
    if reason:
        raise SafetyAbortError(f"RTC path: {reason}")
    env.verify_offset()
    targets = env.robot.offset_pose(path, env.offset)
    limits = SafetyConfig()
    try:
        env.robot.validate_targets(targets, env.state[:6], env.workspace, limits.max_step_m, limits.max_step_rad)
    except env.robot.TargetLimitError as exc:
        raise SafetyAbortError(f"TCP: {exc}") from exc
    age = time.monotonic() - env.capture
    if not 0 <= age < 0.25:
        if delay:
            raise ObservationTimeout(f"Stale RTC prediction ({age * 1000:.1f} ms)")
        return None  # Initial inference expired before any command was submitted.
    seq = env.driver.submit_rlt(
        targets[-count:], env.capture, count, env.workspace, lead=RTC_LEAD, anchor=anchor, final=final
    )
    return seq, {
        "decision": result["decision"],
        "source": "warmup" if result["mode"] == "vla_only" else "online",
        "executed": commands,
        "intermediate": [None] * (count - 1),
        "update_step": result["step"],
        "offset": delay,
    }


def _prefetch(env, event, block):
    prefix = block["executed"][-RTC_LEAD:]
    planned = np.asarray(event["previous_actions"])
    if (
        event.get("inference_delay") != RTC_LEAD
        or planned.shape != prefix.shape
        or not np.allclose(planned, env.robot.offset_pose(prefix, env.offset), atol=1e-6, rtol=0)
    ):
        raise RuntimeError("Backend RTC prefix does not match the active block")
    last = block["executed"][-RTC_LEAD - 1]
    target = np.asarray(event.get("last_target"), dtype=float)
    if target.shape != (6,) or not np.isfinite(target).all():
        raise RuntimeError("Missing RTC command feedback. Restart the updated ROS backend.")
    expected = env.robot.offset_pose(last, env.offset)
    if max(env.robot.endpoint_error(expected, target)) > 1e-6:
        raise RuntimeError("RTC command feedback disagrees with the active plan")
    return dict(
        env.observe(prefetch=event), record=True, prefix_delay=RTC_LEAD, prefix_actions=prefix, rtc_last_command=last
    )


def _predict(client, request):
    result = client.infer(dict(request, rtc_rollout=True))
    if "rtc_abort" in result:
        raise SafetyAbortError(result["rtc_abort"])
    return result


def _poll_key(reward):
    key = reward.poll_interrupt()
    if key == "stop":
        raise KeyboardInterrupt
    return key


def run_segment(client, env, reward, obs, count, remaining, *, vla_only):
    """Run until a labelled boundary, manual switch, discard or limit; abort on any ambiguous handoff."""
    driver = env.driver
    if not driver.supports_rlt_rtc:
        raise RuntimeError("RLT RTC needs the updated ROS backend")
    limit = remaining // count
    predict = partial(_predict, client)
    first = driver.sequence + 1
    plans = {}
    complete = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for attempt in range(3):
                request = dict(obs, record=True, vla_only=vla_only)
                result = predict(request)
                key = _poll_key(reward)
                if key:
                    return [], key
                plan = _submit(env, request, result, count, anchor=None, final=limit == 1)
                if plan:
                    plans[plan[0]] = plan[1]
                    break
                if attempt == 2:
                    raise ObservationTimeout("Initial RTC prediction repeatedly expired")
                obs = env.observe()

            pending = None
            ending = None
            started = False
            while True:
                key = _poll_key(reward)
                if key == "discard":
                    env.stop_servo()
                    return [], key
                if key and not ending:
                    ending = key
                    driver.drain_rlt()
                if pending and not ending and pending[0].done():
                    future, request, anchor = pending
                    seq, plan = _submit(
                        env,
                        request,
                        future.result(),
                        count,
                        anchor=anchor,
                        final=driver.sequence + 1 == first + limit - 1,
                    )
                    plans[seq] = plan
                    pending = None
                event = driver.poll()
                if not event:
                    continue
                seq = first + len(complete)
                kind = event.get("kind")
                if kind == "error":
                    if event.get("session") == driver.session and event["error"] in {
                        "Stale RLT observation",
                        "RLT RTC missed the scheduled handoff",
                    }:
                        raise ObservationTimeout(event["error"])
                    raise RuntimeError(event["error"])
                if event.get("session") != driver.session or type(event.get("seq")) is not int or event["seq"] != seq:
                    raise RuntimeError("Unexpected RTC sequence or session")
                block = plans[seq]
                if kind == "prefetch" and started:
                    if ending:
                        continue
                    if pending or driver.sequence != seq or len(complete) + 1 >= limit:
                        raise RuntimeError("Unexpected RTC prefetch")
                    request = _prefetch(env, event, block)
                    request["vla_only"] = vla_only
                    pending = pool.submit(predict, request), request, event["capture"]
                    continue
                if (
                    type(event.get("steps")) is not int
                    or event["steps"] != count
                    or type(event.get("offset")) is not int
                    or event["offset"] != block["offset"]
                ):
                    raise RuntimeError("Unconfirmed RTC length or offset")
                if kind == "started" and not started:
                    started = True
                    continue
                if kind != "complete" or not started or type(event.get("settled")) is not bool:
                    raise RuntimeError("Missing RTC execution acknowledgement")
                started = False
                complete.append(plans.pop(seq))
                if event["settled"]:
                    if not ending and len(complete) != limit:
                        raise RuntimeError("Unexpected end of RTC segment")
                    # Forget a queued prediction cancelled by drain. Wait for its RPC before reusing the socket.
                    driver.sequence = seq
                    env.completed_at = time.monotonic()
                    if pending:
                        pending[0].result(timeout=0.5)
                    return complete, ending
                if seq + 1 not in plans:
                    raise RuntimeError("Unconfirmed RTC handoff")
        except BaseException:
            # Stop before waiting for an outstanding WebSocket request on worker shutdown.
            env.stop_servo()
            raise
