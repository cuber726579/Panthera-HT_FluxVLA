"""Panthera sessions. check reads local configuration only."""
import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
import logging
import os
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


def run_episode(config, robot, cameras, client, recorder, budget, trigger=None, should_stop=None, on_prediction=None):
    trajectory, session = config.trajectory, config.session
    mapping = JointMapping(config.robot)
    asynchronous = trajectory.inference_mode == 'async'
    idle_sleep_s = min(.005, .25 / config.robot.control_hz)
    pending = None
    chunk = due = 0
    prefill_age = 0
    last_recovery_ns = -1
    hold_reason = None
    last_mode = None
    while True:
        if should_stop and (reason := should_stop()):
            return reason
        for event in robot.drain_events():
            recorder.event(**event)
        status = robot.snapshot()
        cursor, remaining = int(status['cursor']), int(status['remaining'])
        if trigger is not None:
            control_mode = str(status['control_mode'])
            reason = str(status['hold_reason'])
            step = int(status['step'])
            if control_mode and control_mode != last_mode:
                suffix = f' ({reason})' if control_mode == 'HOLD' and reason else ''
                if control_mode == 'HOLD' and reason == 'align_timeout':
                    diff = np.round(status['leader_measured'][:6] - status['measured'][:6], 3).tolist()
                    tol = config.dagger.align_tolerance_rad
                    suffix = (f' (align_timeout: tol={tol:.3f} rad, L-F={diff}; '
                              '从臂已锁定，请松手或轻扶主臂靠近从臂后再按切换键重新接管)')
                label = f'{last_mode} -> {control_mode}{suffix}' if last_mode is not None else f'{control_mode}{suffix}'
                print(f'[step {step}] Mode: {label}', flush=True)
                last_mode = control_mode
            if reason and reason != hold_reason and reason != 'max_steps':
                logging.warning('Follower holding (%s)', reason)
            hold_reason = reason
            event = trigger.poll(step, control_mode)
            if event in ('quit', 'discard', 'end_success', 'end_fail'):
                print(f'[step {step}] Triggered: {event}', flush=True)
                return event
            if event in ('takeover', 'handback'):
                robot.set_mode(event)
            if int(status['step']) >= session.max_steps:
                return
            cameras.health()
            if (client is None or event in ('takeover', 'handback')
                    or control_mode not in ('POLICY', 'HANDING_BACK')
                    or control_mode == 'HANDING_BACK' and np.any(status['velocity'])):
                if pending is not None:
                    client.cancel_pending()
                    pending = None
                prefill_age = 0
                time.sleep(.003)
                continue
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
                if trigger is not None:
                    robot.set_mode('policy_timeout')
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
                if should_stop and (reason := should_stop()):
                    return reason
                accepted = robot.submit(reservation, reply['actions'],
                                        None if asynchronous else trajectory.execute_steps)
                elapsed = time.monotonic() - start
                if on_prediction:
                    on_prediction(elapsed)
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
                reserved = robot.reserve(steps / config.robot.control_hz)
                if reserved is None:  # Mode changed between snapshot and reservation.
                    continue
                reservation, target, measured = reserved
                source = target.copy() if session.state_source == 'previous-target' else measured.copy()
                if trigger is not None and control_mode == 'HANDING_BACK':
                    source[:6] = measured[:6]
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


def _label(event, interactive):
    keys = {'s': 'end_success', 'f': 'end_fail', 'd': 'discard', 'q': 'quit'}
    if not interactive:
        return event, None
    if event in ('discard', 'quit', 'end_fail'):
        return event, None
    if event == 'end_success':
        while True:
            try:
                answer = input('Score [1–5]: ').strip()
            except (KeyboardInterrupt, EOFError):
                return 'end_success', None
            if answer in ('1', '2', '3', '4', '5'):
                return 'end_success', int(answer)

    while True:
        try:
            answer = input('Label [s / f / d / q]: ').strip().lower().split()
        except (KeyboardInterrupt, EOFError):
            return 'quit', None
        if len(answer) == 1 and answer[0] in keys:
            label = keys[answer[0]]
            if label != 'end_success':
                return label, None
            while True:
                try:
                    score = input('Score [1–5]: ').strip()
                except (KeyboardInterrupt, EOFError):
                    return 'end_success', None
                if score in ('1', '2', '3', '4', '5'):
                    return 'end_success', int(score)
        if len(answer) == 2 and answer[0] == 's' and answer[1] in ('1', '2', '3', '4', '5'):
            return 'end_success', int(answer[1])


def _print_controls(mode, config, directory):
    d = config.dagger
    key = 'Space' if d.trigger_key == 'space' else d.trigger_key
    print(f'\n[{mode}] Episode started -> {directory}', flush=True)
    if d.trigger_backend == 'keyboard':
        toggle = ('暂停 POLICY 并对齐，对齐完成即进入 HUMAN，接管中再按交还 POLICY，HOLD 时按重新接管'
                  if mode == 'dagger' else '在 HOLD 状态下重新对齐并恢复 HUMAN 遥操')
        print('快捷键（终端前台直接按，无需回车）:', flush=True)
        print(f'  {key:<7} {toggle}', flush=True)
        print('  s       标记本回合成功并结束回零，随后输入 1–5 分', flush=True)
        print('  f       标记本回合失败（end_fail）并结束回零', flush=True)
        print('  d       丢弃本回合（删除该回合目录）', flush=True)
        print('  q       结束并退出采集', flush=True)
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    elif d.trigger_backend == 'evdev':
        action = '踩住接管 / 松开交还' if d.trigger_mode == 'hold' else '踩踏切换接管 / 交还'
        print(f'脚踏触发器 ({d.trigger_device}, {key}): {action}', flush=True)
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    else:
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    if mode == 'dagger' and d.auto_takeover and d.shadow_track:
        print(f'  [自动接管已开启] 握住主臂偏离 > {d.grab_threshold_rad} rad 持续 {d.grab_time_s}s 自动接管',
              flush=True)


def _episode_directory(log_root, mode):
    root = Path(log_root)
    base = f"{mode}_{time.strftime('%y%m%d-%H%M%S')}"
    candidate = root / base
    suffix = 1
    while candidate.exists():
        candidate = root / f'{base}_{suffix}'
        suffix += 1
    return candidate


def _collect(mode, config, robot, cameras, client, budget, trigger, interactive):
    from .recorder import Recorder
    from .robot import protected_cleanup

    while True:
        if mode == 'dagger' and config.robot.open_gripper_on_start:
            robot.open_gripper()
        directory = _episode_directory(config.recorder.log_root, mode)
        with _closing(Recorder(directory, config.recorder, config.cameras, asdict(config))) as recorder:
            cameras.on_frame = recorder.on_frame
            try:
                robot.begin_episode(mode)
                _print_controls(mode, config, directory)
                try:
                    event = run_episode(config, robot, cameras, client, recorder, budget, trigger)
                except KeyboardInterrupt:
                    event = None
                with protected_cleanup():
                    count = robot.hold()
                    if client:
                        client.cancel_pending()
                    deadline = time.monotonic() + 2
                    while recorder.total_steps < count:
                        for row in robot.drain_events():
                            recorder.event(**row)
                        if time.monotonic() > deadline:
                            raise RuntimeError('Missing end of episode telemetry')
                        time.sleep(.001)
                    cameras.on_frame = None
                    if config.robot.return_to_zero_on_exit:
                        robot.home()
            except BaseException:
                _close_after_error(robot)
                raise
            finally:
                cameras.on_frame = None
            with trigger.paused():
                event, score = _label(event, interactive)
                if event == 'discard':
                    recorder.discard()
                else:
                    success = {'end_success': True, 'end_fail': False}.get(event)
                    recorder.finish(mode, config, success, score)
                if not interactive or event == 'quit':
                    break
                try:
                    if input('Reset scene. Enter to begin, q to quit: ').strip().lower() == 'q':
                        break
                except (KeyboardInterrupt, EOFError):
                    break
    robot.close(return_to_zero=False)


def run(mode, config, *, interactive=None, dry_run=False, trigger=None, control_socket=None):
    if mode == 'check':
        print(f'Configuration OK: {config.robot.robot_config} | {config.policy.model} | {config.policy.endpoint}')
        return
    from .policy_client import PolicyClient
    from .recorder import Recorder
    from .robot import RobotProcess, protected_cleanup

    c, t = config.cameras, config.trajectory
    if mode == 'rollout' and (config.robot.simulated or c.simulated):
        raise ValueError('Select dry-run for simulated devices')
    dual = mode in ('dagger', 'teleop')
    if dual != config.dagger.enabled:
        raise ValueError('teleop/dagger require dagger.enabled=true; rollout/dry-run require false')
    if interactive is None:
        requested = os.environ.get('FLUXVLA_INTERACTIVE', '').strip().lower() in ('1', 'true', 'yes')
        interactive = (requested and (dual or mode in ('rollout', 'dry-run'))
                       or (dual or mode == 'rollout') and sys.stdin.isatty())
    with ExitStack() as stack:
        budget = DelayBudget(config.robot.control_hz, t.rtc_initial_delay_s, t.rtc_margin_steps,
                             t.rtc_delay_steps, horizon=t.horizon)
        client = None
        if mode != 'teleop':
            client = stack.enter_context(_closing(PolicyClient(config.policy)))
            dummy = {key: np.zeros((c.camera_height, c.camera_width, 3), np.uint8) for key in CAMERA_KEYS}
            dummy.update(qpos=np.zeros(7, np.float32), task_description=config.session.instruction)
            rtc = _rtc_request(t, np.tile(dummy['qpos'], (t.horizon, 1)), budget.steps())
            samples = client.warmup(dummy, config.policy.warmup_runs, rtc=rtc, prefill_interval=t.prefill_interval)
            if client.action_horizon != t.horizon:
                raise ValueError(f'Configured action horizon {t.horizon}, policy returned {client.action_horizon}')
            for sample in samples:
                budget.observe(sample)
        cameras = stack.enter_context(_closing(Cameras(c)))
        if dual:
            from .trigger import make_trigger
            trigger = trigger or make_trigger(config.dagger)
            trigger.start()
            stack.callback(trigger.close)
        robot_options = {'cockpit': True} if control_socket else {}
        robot = stack.enter_context(_closing(RobotProcess(config, dry_run=dry_run or mode == 'dry-run', **robot_options)))
        if control_socket:
            from .cockpit_bridge import cockpit_session
            return cockpit_session(control_socket, mode, config, robot, cameras, client, budget, trigger)
        if dual:
            return _collect(mode, config, robot, cameras, client, budget, trigger, interactive)
        while True:
            if config.robot.open_gripper_on_start:
                robot.open_gripper()
            directory = _episode_directory(config.recorder.log_root, mode)
            recorder = Recorder(directory, config.recorder, c, asdict(config))
            with _closing(recorder):
                cameras.on_frame = recorder.on_frame
                try:
                    try:
                        run_episode(config, robot, cameras, client, recorder, budget)
                    except KeyboardInterrupt:
                        print('Episode interrupted.')
                    with protected_cleanup():
                        cameras.on_frame = None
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
    parser.add_argument('mode', choices=['check', 'dry-run', 'rollout', 'dagger', 'teleop'], nargs='?', default='check')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--control-socket', type=Path, default=os.environ.get('FLUXVLA_CONTROL_SOCKET') or None)
    parser.add_argument('--interactive', action='store_true', help='Read additional episodes from stdin')
    parser.add_argument('--dry-run', action='store_true', help='Read-only follower in teleop/dagger')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='SECTION.KEY=VALUE')
    args = parser.parse_args()
    dual = args.mode in ('dagger', 'teleop')
    if args.dry_run and not dual:
        parser.error('--dry-run applies to teleop/dagger')
    path = args.config or (DEFAULT_CONFIG.with_name('openpi_panthera_15000_dagger.yaml') if dual else DEFAULT_CONFIG)
    try:
        run(args.mode, DeployConfig.load(path, args.overrides), dry_run=args.dry_run,
            interactive=True if args.interactive else None, control_socket=args.control_socket)
    except KeyboardInterrupt:
        if not args.control_socket:
            raise


if __name__ == '__main__':
    main()
