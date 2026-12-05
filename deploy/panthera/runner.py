"""Panthera sessions. check reads local configuration only."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import logging
from pathlib import Path
import sys
import time

import numpy as np

from .cameras import CAMERA_KEYS, Cameras
from .config import DEFAULT_CONFIG, DeployConfig
from .trajectory import DelayBudget, JointMapping


def _rtc_request(trajectory, actions, prefix):
    if not prefix or trajectory.rtc_method == 'none':
        return None
    return dict(actions=actions, prefix_len=prefix, config=dict(
        method=trajectory.rtc_method, use_vjp=trajectory.rtc_use_vjp,
        decay_end=min(len(actions), prefix + trajectory.rtc_decay_steps),
        max_guidance_weight=trajectory.rtc_guidance_weight))


def run_episode(config, robot, cameras, client, recorder, budget):
    trajectory, session = config.trajectory, config.session
    mapping = JointMapping(config.robot)
    asynchronous = trajectory.inference_mode == 'async'
    idle_sleep_s = min(.005, .25 / config.robot.control_hz)
    pending = None
    chunk = due = 0
    prefill_age = 0
    last_recovery_ns = -1
    while True:
        for event in robot.drain_events():
            recorder.event(**event)
        status = robot.snapshot()
        cursor, remaining = int(status['cursor']), int(status['remaining'])
        if cursor >= session.max_steps:
            return
        cameras.health()
        if pending is not None:
            reservation, start, request_id, reuse_prefill = pending
            poll_timeout_s = idle_sleep_s
            if reservation.boundary_ns is not None:
                rem_s = max(0.0, (reservation.boundary_ns - time.monotonic_ns()) * 1e-9)
                poll_timeout_s = min(idle_sleep_s, rem_s)
            try:
                reply = client.poll(poll_timeout_s)
            except TimeoutError:
                recorder.event(event='prediction', chunk=chunk, request_id=request_id,
                               accepted=False, discard_reason='policy_timeout', reuse_prefill=reuse_prefill)
                budget.observe(time.monotonic() - start)
                prefill_age = 0
                pending = None
                due = cursor
                chunk += 1
                continue
            if (reply is None and reservation.boundary_ns is not None
                    and time.monotonic_ns() >= reservation.boundary_ns):
                # The remote REP worker may still be busy. Queue the recovery on a new socket.
                client.cancel_pending()
                prefill_age = 0
                budget.observe(time.monotonic() - start)
                recorder.event(event='prediction', chunk=chunk, request_id=request_id, accepted=False,
                               prefix_len=reservation.prefix_len, discard_reason='deadline', reuse_prefill=reuse_prefill)
                chunk += 1
                last_recovery_ns = time.monotonic_ns()
                pending = None
                continue
            if reply is not None:
                if reply['request_id'] != request_id:
                    raise RuntimeError('Unexpected policy request ID')
                accepted = robot.submit(reservation, reply['actions'],
                                        None if asynchronous else trajectory.execute_steps)
                elapsed = time.monotonic() - start
                budget.observe(elapsed)
                recorder.event(event='prediction', chunk=chunk, request_id=request_id, accepted=accepted,
                               reuse_prefill=reuse_prefill,
                               prefix_len=reservation.prefix_len, origin_ns=reservation.origin_ns,
                               boundary_ns=reservation.boundary_ns, end_to_end_s=elapsed,
                               rtc_method=reply['rtc_method'], actions=reply['actions'].tolist())
                chunk += 1
                # A late result leaves the control loop braking. Request recovery immediately.
                if not accepted:
                    due = cursor
                    prefill_age = 0
                pending = None
                continue
            if poll_timeout_s > 0:
                continue
        elif remaining < session.max_steps - cursor:
            ready = (not remaining or asynchronous and
                     (cursor >= due or remaining <= budget.steps() + 1))
            # A zero-prefix recovery can rebase only after braking has settled.
            # This also keeps the read-only and simulated trajectories consistent.
            if ready and not remaining and (np.any(status['velocity']) or status['tick_ns'] < last_recovery_ns):
                time.sleep(.005)
                continue
            if ready:
                start = time.monotonic()
                obs, frames = cameras.read_latest()
                steps = budget.steps() if asynchronous and remaining else 0
                reservation, target, measured = robot.reserve(steps / config.robot.control_hz)
                source = target if session.state_source == 'previous-target' else measured
                obs.update(qpos=mapping.to_policy(source).astype(np.float32),
                           task_description=session.instruction)
                prefix = reservation.prefix_len
                rtc = _rtc_request(trajectory, reservation.rtc_actions, prefix)
                reuse_prefill = (asynchronous and prefix > 0 and 0 < prefill_age < trajectory.prefill_interval)
                prefill_age = prefill_age + 1 if reuse_prefill else 1
                request_id = client.submit(obs, rtc=rtc, seed=session.seed + chunk, reuse_prefill=reuse_prefill)
                recorder.observation(chunk, obs)
                recorder.event(event='inference_request', chunk=chunk, request_id=request_id,
                               state=obs['qpos'].tolist(), cursor=cursor, frames=frames,
                               target_sdk=target.tolist(), measured_sdk=measured.tolist(),
                               prefix_len=prefix, seed=session.seed + chunk, reuse_prefill=reuse_prefill)
                pending = reservation, start, request_id, reuse_prefill
                due = cursor + budget.trigger_after(trajectory.execute_steps)
                continue
        time.sleep(idle_sleep_s)


def _close_after_error(resource):
    try:
        resource.close()
    except Exception:
        logging.exception('Cleanup of %s also failed', type(resource).__name__)


@contextmanager
def _closing(resource):
    try:
        yield resource
    except BaseException:
        _close_after_error(resource)
        raise
    else:
        resource.close()


def run(mode, config, *, interactive=None):
    if mode == 'check':
        print(f'Configuration OK: {config.robot.robot_config} | {config.policy.model} | {config.policy.endpoint}')
        return
    from .policy_client import PolicyClient
    from .recorder import Recorder
    from .robot import RobotProcess, protected_cleanup

    c, t = config.cameras, config.trajectory
    if mode == 'rollout' and (config.robot.simulated or c.simulated):
        raise ValueError('Select dry-run for simulated devices')
    interactive = mode == 'rollout' and sys.stdin.isatty() if interactive is None else interactive
    with ExitStack() as stack:
        client = stack.enter_context(_closing(PolicyClient(config.policy)))
        dummy = {key: np.zeros((c.camera_height, c.camera_width, 3), np.uint8) for key in CAMERA_KEYS}
        dummy.update(qpos=np.zeros(7, np.float32), task_description=config.session.instruction)
        budget = DelayBudget(config.robot.control_hz, t.rtc_initial_delay_s, t.rtc_margin_steps,
                             t.rtc_delay_steps, horizon=t.horizon)
        rtc = _rtc_request(t, np.tile(dummy['qpos'], (t.horizon, 1)), budget.steps())
        samples = client.warmup(dummy, config.policy.warmup_runs, rtc=rtc, prefill_interval=t.prefill_interval)
        if client.action_horizon != t.horizon:
            raise ValueError(f'Configured action horizon {t.horizon}, policy returned {client.action_horizon}')
        for sample in samples:
            budget.observe(sample)
        cameras = stack.enter_context(_closing(Cameras(c)))
        robot = stack.enter_context(_closing(RobotProcess(config, dry_run=mode == 'dry-run')))
        while True:
            directory = Path(config.recorder.log_root) / f'{time.time_ns()}_{mode}'
            recorder = Recorder(directory, config.recorder, c, asdict(config))
            with _closing(recorder):
                cameras.on_frame = recorder.on_frame
                try:
                    try:
                        run_episode(config, robot, cameras, client, recorder, budget)
                    except KeyboardInterrupt:
                        print('Episode interrupted.')
                    with protected_cleanup():
                        if interactive:
                            client.cancel_pending()
                            if config.robot.return_to_zero_on_exit:
                                robot.home()
                            else:
                                robot.hold()
                        for event in robot.drain_events():
                            recorder.event(**event)
                        if not interactive:
                            robot.close()
                except BaseException:
                    # Stop motion before waiting for a recorder flush.
                    _close_after_error(robot)
                    raise
                finally:
                    cameras.on_frame = None
            if not interactive:
                return
            try:
                answer = input('Reset the scene, then press Enter to start, type a new instruction, '
                               'or q to quit: ').strip()
            except (EOFError, KeyboardInterrupt):
                break
            if answer.lower() in ('q', 'quit'):
                break
            if answer:
                config.session.instruction = answer
        # The robot already parked before the prompt. Stop it there.
        robot.close(return_to_zero=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'dry-run', 'rollout'], nargs='?', default='check')
    parser.add_argument('--config', default=DEFAULT_CONFIG, type=Path)
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='SECTION.KEY=VALUE')
    args = parser.parse_args()
    run(args.mode, DeployConfig.load(args.config, args.overrides))


if __name__ == '__main__':
    main()
