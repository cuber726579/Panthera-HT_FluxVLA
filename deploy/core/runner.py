"""Session resources and multi-episode orchestration."""
import argparse
from contextlib import ExitStack, contextmanager
import logging
from pathlib import Path
import sys
import time
from typing import Protocol

import numpy as np

from deploy.cameras import CameraHub
from deploy.control.ipc import protected_cleanup
from deploy.control.process import RobotProcess
from deploy.robots import RobotRegistry
from .config import DEFAULT_CONFIG, DEFAULT_DAGGER_CONFIG, DeployConfig
from .policy_client import PolicyClient
from .recorder import Recorder, RecorderPolicy
from .scheduler import InferenceScheduler
from .trigger import LABELS, make_trigger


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


def _prompt_score():
    while True:
        try:
            answer = input('Score [1–5]: ').strip()
        except (KeyboardInterrupt, EOFError):
            return None
        if answer in ('1', '2', '3', '4', '5'):
            return int(answer)


def _label(event, interactive):
    if not interactive:
        return event, None
    if event in ('discard', 'quit', 'end_fail'):
        return event, None
    if event == 'end_success':
        return 'end_success', _prompt_score()

    while True:
        try:
            answer = input('Label [s / f / d / q]: ').strip().lower().split()
        except (KeyboardInterrupt, EOFError):
            return 'quit', None
        if len(answer) == 1 and answer[0] in LABELS:
            label = LABELS[answer[0]]
            return (label, _prompt_score()) if label == 'end_success' else (label, None)
        if len(answer) == 2 and answer[0] == 's' and answer[1] in ('1', '2', '3', '4', '5'):
            return 'end_success', int(answer[1])


def _print_controls(mode, config, directory):
    d = config.dagger
    t = d.trigger
    key = 'Space' if t.key == 'space' else t.key
    print(f'\n[{mode}] Episode started -> {directory}', flush=True)
    if t.backend == 'keyboard':
        toggle = ('暂停 POLICY 并对齐，对齐完成即进入 HUMAN，接管中再按交还 POLICY，HOLD 时按重新接管'
                  if mode == 'dagger' else '在 HOLD 状态下重新对齐并恢复 HUMAN 遥操')
        print('快捷键（终端前台直接按，无需回车）:', flush=True)
        print(f'  {key:<7} {toggle}', flush=True)
        print('  s       标记本回合成功并结束回零，随后输入 1–5 分', flush=True)
        print('  f       标记本回合失败（end_fail）并结束回零', flush=True)
        print('  d       丢弃本回合（删除该回合目录）', flush=True)
        print('  q       结束并退出采集', flush=True)
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    elif t.backend == 'evdev':
        action = '踩住接管 / 松开交还' if t.mode == 'hold' else '踩踏切换接管 / 交还'
        print(f'脚踏触发器 ({t.device}, {key}): {action}', flush=True)
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    else:
        print('  Ctrl+C  中断当前回合，回零后输入成功/失败，成功后再输入 1–5 分', flush=True)
    if mode == 'dagger' and d.auto_takeover.enabled and d.shadow.enabled:
        print(f'  [自动接管已开启] 握住主臂偏离 > {d.auto_takeover.grab_threshold_rad} rad '
              f'持续 {d.auto_takeover.grab_time_s}s 自动接管', flush=True)


def _episode_directory(log_root, mode):
    root = Path(log_root)
    base = f"{mode}_{time.strftime('%y%m%d-%H%M%S')}"
    candidate = root / base
    suffix = 1
    while candidate.exists():
        candidate = root / f'{base}_{suffix}'
        suffix += 1
    return candidate


class SessionHook(Protocol):
    policy: RecorderPolicy

    def on_episode_start(self, mode, directory, robot): ...
    def poll_control(self, status, robot, client): ...
    def select_policy_state(self, status, target, measured): ...
    def on_policy_timeout(self, robot): ...
    def on_episode_end(self, event, robot, client, cameras, recorder): ...
    def after_episode(self, event, recorder) -> bool: ...


class RolloutHook:
    policy = RecorderPolicy()

    def __init__(self, config, interactive=False):
        self.config, self.interactive = config, interactive

    def on_episode_start(self, mode, directory, robot):
        pass

    def poll_control(self, status, robot, client):
        return 'done' if status['cursor'] >= self.config.session.max_steps else 'infer'

    def select_policy_state(self, status, target, measured):
        return target.copy() if self.config.session.state_source == 'previous-target' else measured.copy()

    def on_policy_timeout(self, robot):
        pass

    def on_episode_end(self, event, robot, client, cameras, recorder):
        with protected_cleanup():
            cameras.on_frame = None
            if self.interactive:
                client.cancel_pending()
                if self.config.robot.homing.on_exit:
                    robot.home()
                else:
                    robot.hold()
            for row in robot.drain_events():
                recorder.event(**row)
            if not self.interactive:
                robot.close()

    def after_episode(self, event, recorder):
        # Flush recording before prompting for the next episode.
        recorder.close()
        if not self.interactive:
            return False
        try:
            answer = input('Reset the scene, then press Enter to start, type a new instruction, '
                           'or q to quit: ').strip()
        except (EOFError, KeyboardInterrupt):
            return False
        if answer.lower() in ('q', 'quit'):
            return False
        if answer:
            self.config.session.instruction = answer
        return True


class CollectionHook(RolloutHook):
    policy = RecorderPolicy(strict_init=True, sync_events=True, track_segments=True)

    def __init__(self, config, trigger, interactive=False):
        super().__init__(config, interactive)
        self.trigger, self.n = trigger, config.spec.arm_dof
        self.last_mode = self.hold_reason = None

    def on_episode_start(self, mode, directory, robot):
        self.mode = mode
        self.last_mode = self.hold_reason = None
        robot.begin_episode(mode)
        _print_controls(mode, self.config, directory)

    def poll_control(self, status, robot, client):
        control_mode = str(status['control_mode'])
        reason = str(status['hold_reason'])
        step = int(status['step'])
        if control_mode and control_mode != self.last_mode:
            suffix = f' ({reason})' if control_mode == 'HOLD' and reason else ''
            if control_mode == 'HOLD' and reason == 'align_timeout':
                diff = np.round(status['leader_measured'][:self.n] - status['measured'][:self.n], 3).tolist()
                tol = self.config.dagger.align.tolerance_rad
                suffix = (f' (align_timeout: tol={tol:.3f} rad, L-F={diff}; '
                          '从臂已锁定，请松手或轻扶主臂靠近从臂后再按切换键重新接管)')
            label = f'{self.last_mode} -> {control_mode}{suffix}' if self.last_mode is not None else f'{control_mode}{suffix}'
            print(f'[step {step}] Mode: {label}', flush=True)
            self.last_mode = control_mode
        if reason and reason != self.hold_reason and reason != 'max_steps':
            logging.warning('Follower holding (%s)', reason)
        self.hold_reason = reason
        event = self.trigger.poll(step, control_mode)
        if event in ('quit', 'discard', 'end_success', 'end_fail'):
            print(f'[step {step}] Triggered: {event}', flush=True)
            return event
        if event in ('takeover', 'handback'):
            robot.set_mode(event)
        if step >= self.config.session.max_steps:
            return 'done'
        if (client is None or event in ('takeover', 'handback')
                or control_mode not in ('POLICY', 'HANDING_BACK')
                or control_mode == 'HANDING_BACK' and np.any(status['velocity'])):
            return 'pause'
        return 'infer'

    def select_policy_state(self, status, target, measured):
        source = super().select_policy_state(status, target, measured)
        if status['control_mode'] == 'HANDING_BACK':
            source[:self.n] = measured[:self.n]
        return source

    def on_policy_timeout(self, robot):
        robot.set_mode('policy_timeout')

    def on_episode_end(self, event, robot, client, cameras, recorder):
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
            if self.config.robot.homing.on_exit:
                robot.home()

    def after_episode(self, event, recorder):
        # Keep the trigger paused continuously through labeling, flushing, and reset prompt.
        with self.trigger.paused():
            label, score = _label(event, self.interactive)
            if label == 'discard':
                recorder.discard()
            else:
                success = {'end_success': True, 'end_fail': False}.get(label)
                recorder.finish(self.mode, self.config, success, score)
                recorder.close()
            if not self.interactive or label == 'quit':
                return False
            try:
                return input('Reset scene. Enter to begin, q to quit: ').strip().lower() != 'q'
            except (KeyboardInterrupt, EOFError):
                return False


def run_episode(config, robot, cameras, client, recorder, scheduler, hook: SessionHook, *, clock=time):
    scheduler.reset()
    while True:
        for event in robot.drain_events():
            recorder.event(**event)
        status = robot.snapshot()
        action = hook.poll_control(status, robot, client)
        if action == 'done':
            return None
        if action not in ('pause', 'infer'):
            return action
        cameras.health()
        if action == 'pause':
            scheduler.cancel(client)
            clock.sleep(.003)
        else:
            scheduler.tick(status, cameras, robot, client, recorder, hook)


class SessionRunner:
    def __init__(self, config, *, robot_factory=None, camera_factory=None,
                 client_factory=None, recorder_factory=None, episode=None):
        self.config = config
        self.robot_factory = robot_factory or RobotProcess
        self.camera_factory = camera_factory or CameraHub
        self.client_factory = client_factory or PolicyClient
        self.recorder_factory = recorder_factory or Recorder
        self.episode = episode or run_episode

    def run(self, mode, *, interactive=None, dry_run=False, trigger=None):
        cfg = self.config
        if mode == 'check':
            adapter = RobotRegistry.get(cfg.robot.type)
            describe = getattr(adapter, 'describe', None)
            label = describe(cfg.robot) if describe else cfg.robot.type
            print(f'Configuration OK: {label} | {cfg.policy.model} | {cfg.policy.endpoint}')
            return
        c, spec = cfg.cameras, cfg.spec
        if mode == 'rollout' and (cfg.robot.simulated or c.simulated or
                                  any(s.backend == 'simulated' for s in c.streams.values())):
            raise ValueError('Select dry-run for simulated devices')
        dual = mode in ('dagger', 'teleop')
        if dual != cfg.dagger.enabled:
            raise ValueError('teleop/dagger require dagger.enabled=true; rollout/dry-run require false')
        if interactive is None:
            interactive = (dual or mode == 'rollout') and sys.stdin.isatty()
        with ExitStack() as stack:
            scheduler = InferenceScheduler(cfg)
            limits = RobotRegistry.get(cfg.robot.type).load_limits(cfg.robot, cfg.dagger)
            client = None
            if mode != 'teleop':
                client = stack.enter_context(_closing(self.client_factory(
                    cfg.policy, image_keys=c.camera_keys, action_dim=spec.total_dof)))
                scheduler.warmup(client)
            cameras = stack.enter_context(_closing(self.camera_factory(c)))
            if dual:
                trigger = trigger or make_trigger(cfg.dagger.trigger)
                trigger.start()
                stack.callback(trigger.close)
                hook = CollectionHook(cfg, trigger, interactive)
            else:
                hook = RolloutHook(cfg, interactive)
            robot = stack.enter_context(_closing(self.robot_factory(cfg, dry_run=dry_run or mode == 'dry-run')))
            while True:
                if mode != 'teleop' and spec.gripper_dof and cfg.robot.gripper.open_on_start:
                    robot.open_gripper()
                if not self._run_episode(mode, robot, cameras, client, scheduler, limits, hook):
                    break
            if dual or interactive:
                robot.close(return_to_zero=False)

    def _run_episode(self, mode, robot, cameras, client, scheduler, limits, hook):
        cfg, spec = self.config, self.config.spec
        directory = _episode_directory(cfg.recorder.log_root, mode)
        parameters = dict(cfg.to_dict(), robot_type=spec.robot_type, joint_names=spec.joint_names,
                          arm_dof=spec.arm_dof, gripper_dof=spec.gripper_dof, fps=cfg.robot.control_hz,
                          joint_limits=dict(lower=limits.lower.tolist(), upper=limits.upper.tolist()))
        recorder = self.recorder_factory(directory, cfg.recorder, cfg.cameras, parameters,
                                         policy=hook.policy, camera_keys=cfg.cameras.camera_keys)
        cameras.on_frame = recorder.on_frame
        try:
            hook.on_episode_start(mode, directory, robot)
            try:
                event = self.episode(cfg, robot, cameras, client, recorder, scheduler, hook)
            except KeyboardInterrupt:
                print('Episode interrupted.')
                event = None
            hook.on_episode_end(event, robot, client, cameras, recorder)
        except BaseException:
            # Stop motion and detach cameras before waiting for a recorder flush.
            cameras.on_frame = None
            _close_after_error(robot)
            _close_after_error(recorder)
            raise
        finally:
            cameras.on_frame = None
        try:
            return hook.after_episode(event, recorder)
        except BaseException:
            _close_after_error(recorder)
            raise


def run(mode, config, **kwargs):
    return SessionRunner(config).run(mode, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['check', 'dry-run', 'rollout', 'dagger', 'teleop'], nargs='?', default='check')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--dry-run', action='store_true', help='Read-only follower in teleop/dagger')
    parser.add_argument('--set', dest='overrides', action='append', default=[], metavar='SECTION.KEY=VALUE')
    args = parser.parse_args()
    dual = args.mode in ('dagger', 'teleop')
    if args.dry_run and not dual:
        parser.error('--dry-run applies to teleop/dagger')
    path = args.config or (DEFAULT_DAGGER_CONFIG if dual else DEFAULT_CONFIG)
    run(args.mode, DeployConfig.load(path, args.overrides), dry_run=args.dry_run)


if __name__ == '__main__':
    main()
