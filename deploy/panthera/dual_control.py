"""Dual-arm servo and episode state, owned exclusively by the spawned robot process."""
import logging
import math
from pathlib import Path
import signal
import time
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import yaml

from .leader import JointLimits
from .robot import Health, SDKBackend, _STATE, preflight_dual
from .trajectory import JointMapping, JointTrackingError, SafetyProjector, TeleopProjector, TrajectoryBuffer, acceleration_step, braking_speed


class DualControl:
    def __init__(self, config, limits):
        self.r, self.d = config.robot, config.dagger
        self.limits = limits
        self.policy = SafetyProjector(self.r, limits.lower[:6], limits.upper[:6])
        self.human = TeleopProjector(self.r, self.d, limits)
        self.buffer = TrajectoryBuffer(self.policy, JointMapping(self.r), config.session.max_steps,
                                       config.trajectory.horizon)
        self.q = self.leader_target = None
        self.v = np.zeros(6)
        self.leader_v = np.zeros(6)
        self._homing_follower_speed = self._homing_leader_speed = None
        self.episode = None
        self.mode, self.reason = 'HOLD', ''
        self.step = self.segment = self.plan = 0
        self.grab_since = self.diverged_since = None
        self.armed_anchor = self.armed_moved_since = None
        self._skip_armed = False
        self.brake_human = False
        self.origins = {}
        self.source = None
        self.entered = 0
        self.parked = False
        self.mit_all = self.d.follower_teleop_mode == 'mit_all'
        self.mit_teleop = self.d.follower_teleop_mode in ('mit', 'mit_all')
        self.prev_q = None
        self._was_mit_human = False

    def change(self, mode, now, reason=''):
        if self.mode == 'HUMAN':
            self.brake_human = True
        self.buffer.clear()
        self.mode, self.reason, self.entered = mode, reason, now
        self.grab_since = self.diverged_since = None
        self.armed_anchor = self.armed_moved_since = None
        self._skip_armed = False
        self.leader_v = np.zeros(6)
        self._homing_follower_speed = self._homing_leader_speed = None

    def begin(self, episode, now):
        if episode not in ('teleop', 'dagger'):
            raise ValueError(f'Unknown episode mode {episode}')
        self.parked = False
        self.episode = episode
        self.step = self.buffer.cursor = self.plan = 0
        self.segment, self.source = -1, None
        self.change('ALIGNING' if episode == 'teleop' else 'POLICY', now)

    def request(self, event, now):
        if not self.episode:
            return
        if event == 'policy_timeout' and self.mode in ('POLICY', 'HANDING_BACK'):
            self.change('HOLD', now, 'policy_timeout')
        elif event == 'takeover' and self.mode in ('POLICY', 'HOLD', 'HANDING_BACK'):
            self.change('ALIGNING', now)
        elif event == 'handback' and self.episode == 'dagger' and self.mode in ('ALIGNING', 'ARMED', 'HUMAN'):
            self.change('HANDING_BACK', now)

    def can_infer(self):
        return self.episode == 'dagger' and (self.mode == 'POLICY' or
                self.mode == 'HANDING_BACK' and not self.v.any())

    def install(self, reservation, actions, limit, next_tick):
        if not self.can_infer() or self.mode == 'HANDING_BACK' and reservation.prefix_len:
            return False
        try:
            accepted = self.buffer.install(reservation, actions, self.q, self.v, next_tick=next_tick, limit=limit)
        except ValueError:
            self.change('HOLD', time.monotonic_ns(), 'policy_target')
            return False
        if accepted:
            self.mode = 'POLICY'
            self.brake_human = False
            self.plan += 1
            old = self.origins
            self.origins = {}
            boundary = reservation.boundary_ns
            action_index = reservation.prefix_len
            for due, _, _, _ in self.buffer.points:
                if boundary is not None and due < boundary:
                    self.origins[due] = old[due]
                else:
                    self.origins[due] = self.plan, action_index
                    action_index += 1
        return accepted

    def brake(self):
        if self.brake_human:
            return self.human.project(self.q, self.q, self.v)
        return self.policy.brake(self.q, self.v)

    def _rebase_from_mit(self, feedback, follower_vel):
        self._was_mit_human = False
        grip = float(feedback[6]) if self.q is None else float(self.q[6])
        self.q = np.clip(np.r_[feedback[:6], grip], self.limits.lower, self.limits.upper)
        fv = np.zeros(6) if follower_vel is None else np.asarray(follower_vel[:6], dtype=np.float64)
        dt, acc = self.human.dt, self.human.acceleration
        lo = np.maximum(-self.human.velocity, -braking_speed(self.q[:6] - self.limits.lower[:6], dt, acc))
        hi = np.minimum(self.human.velocity, braking_speed(self.limits.upper[:6] - self.q[:6], dt, acc))
        self.v = np.clip(fv, lo, np.maximum(lo, hi))

    def follower_mit_step(self, leader, leader_vel, measured, dry_run):
        q = np.clip(leader, self.limits.lower, self.limits.upper)
        if not dry_run:
            error = float(np.max(abs(q[:6] - measured[:6])))
            if error > self.d.teleop_tracking_error:
                raise JointTrackingError(f'Human joint tracking error {error:.3f} rad exceeds '
                                         f'{self.d.teleop_tracking_error} rad')
        self.q = q
        self.v = np.zeros(6) if leader_vel is None else np.asarray(leader_vel[:6], dtype=np.float64).copy()
        self._was_mit_human = True
        return q

    def _homing_speeds(self, home_follower, leader_active=True):
        if self._homing_follower_speed is not None and self._homing_leader_speed is not None:
            return self._homing_follower_speed, self._homing_leader_speed
        v_home = min(self.r.return_zero_velocity, self.r.command_velocity,
                     self.r.max_joint_step * self.r.control_hz)
        v_f = v_l = v_home
        if home_follower and leader_active and self.q is not None and self.leader_target is not None:
            d_f = float(np.max(np.abs(self.q[:6])))
            d_l = float(np.max(np.abs(self.leader_target[:6] - self.d.leader_rest_pose)))
            if d_f > 1e-6 and d_l > 1e-6:
                if d_l < d_f:
                    v_l = v_home * (d_l / d_f)
                elif d_f < d_l:
                    v_f = v_home * (d_f / d_l)
        self._homing_follower_speed, self._homing_leader_speed = v_f, v_l
        return v_f, v_l

    def check_armed_motion(self, now, leader):
        if self.mode != 'ARMED':
            return False
        if self.armed_anchor is None:
            self.armed_anchor = leader.copy()
            self.leader_target = np.clip(leader, self.limits.lower, self.limits.upper)
        joint_moved = float(np.max(np.abs(leader[:6] - self.armed_anchor[:6]))) > self.d.armed_joint_threshold_rad
        grip_moved = abs(float(leader[6] - self.armed_anchor[6])) > self.d.armed_gripper_threshold_rad
        if joint_moved or grip_moved:
            if self.armed_moved_since is None:
                self.armed_moved_since = now
        else:
            self.armed_moved_since = None
        if (self.armed_moved_since is not None
                and now - self.armed_moved_since >= self.d.armed_motion_time_s * 1e9):
            self.mode = 'HUMAN'
            self.armed_anchor = self.armed_moved_since = None
            return True
        return False

    def follower_tick(self, now, measured, leader, dry_run, *, leader_vel=None, follower_vel=None,
                      home_follower=True, open_gripper=False, leader_active=True):
        if self.q is None:
            if np.any(measured < self.limits.lower) or np.any(measured > self.limits.upper):
                raise ValueError('Follower initial pose outside dual-arm limits')
            self.q = measured.copy()
        feedback = self.q if dry_run else measured
        requested = None
        origin = (None, None)
        if self.mode != 'HUMAN' and self._was_mit_human:
            self._rebase_from_mit(feedback, follower_vel)
        if self.mode == 'POLICY' and self.d.auto_takeover and self.d.shadow_track and self.leader_target is not None:
            grabbed = max(abs(leader[:6] - self.leader_target[:6])) > self.d.grab_threshold_rad
            self.grab_since = (self.grab_since or now) if grabbed else None
            if self.grab_since is not None and now - self.grab_since >= self.d.grab_time_s * 1e9:
                self.change('ALIGNING', now)
                self._skip_armed = True
        if self.mode == 'POLICY':
            due = self.buffer.points[0][0] if self.buffer.points else None
            q, v = self.buffer.step(now, self.q, self.v, feedback)
            requested = self.buffer.requested_sdk
            if requested is not None:
                origin = self.origins.pop(due)
            source = 'policy' if requested is not None else 'braking'
        if (self.mode == 'ALIGNING' and self.source == 'aligning' and not self.v.any()
                and now - self.entered < self.d.align_timeout_s * 1e9
                and max(abs(leader[:6] - measured[:6])) <= self.d.align_tolerance_rad):
            if self.d.wait_for_leader_motion and not self._skip_armed:
                self.mode = 'ARMED'
                self.entered = now
                self.armed_anchor = leader.copy()
                self.armed_moved_since = None
                self.leader_target = np.clip(leader, self.limits.lower, self.limits.upper)
            else:
                self.mode = 'HUMAN'
                self._skip_armed = False
        elif self.mode == 'ARMED':
            self.check_armed_motion(now, leader)
        if self.mode == 'HUMAN':
            if self.mit_teleop:
                q = self.follower_mit_step(leader, leader_vel, measured, dry_run)
                v = self.v
            else:
                q, v = self.human.project(leader, self.q, self.v)
                error = max(np.max(abs(target[:6] - feedback[:6])) for target in (self.q, q))
                if error > self.d.teleop_tracking_error:
                    raise JointTrackingError(f'Human joint tracking error {error:.3f} rad exceeds '
                                             f'{self.d.teleop_tracking_error} rad')
            diverged = max(abs(leader[:6] - q[:6])) > self.d.divergence_limit_rad
            self.diverged_since = (self.diverged_since or now) if diverged else None
            if self.diverged_since is not None and now - self.diverged_since >= self.d.divergence_time_s * 1e9:
                self.change('HOLD', now, 'divergence')
            source = 'human'
        if self.mode in ('ALIGNING', 'ARMED', 'HANDING_BACK', 'HOLD', 'HOMING'):
            if self._was_mit_human:
                self._rebase_from_mit(feedback, follower_vel)
            q, v = (self.q, self.v) if self.mode == 'HOMING' else self.brake()
            source = 'braking' if v.any() or self.mode == 'HANDING_BACK' else self.mode.lower()
            if self.mode == 'ALIGNING':
                if now - self.entered >= self.d.align_timeout_s * 1e9:
                    diff = leader[:6] - measured[:6]
                    logging.warning('Align timed out (tol=%.3f rad, max=%.3f rad, L-F=%s)',
                                    self.d.align_tolerance_rad, float(np.max(np.abs(diff))),
                                    np.round(diff, 3).tolist())
                    self.change('HOLD', now, 'align_timeout')
                    source = 'hold'
            elif self.mode == 'HOMING' and home_follower:
                v_f, _ = self._homing_speeds(home_follower, leader_active)
                q = self.q.copy()
                q[:6], v = acceleration_step(np.zeros(6), self.q[:6], self.v, dt=1/self.r.control_hz,
                    max_velocity=v_f,
                    acceleration=self.r.command_acceleration, lower=self.policy.lower, upper=self.policy.upper)
                self.policy.validate(q, v, self.q, self.v, feedback)
            elif self.mode == 'HOLD' and open_gripper:
                q = q.copy()
                grip_step = self.r.max_gripper_step * abs(self.r.gripper_open - self.r.gripper_closed)
                delta = self.r.gripper_open - self.q[6]
                q[6] = self.r.gripper_open if abs(delta) <= grip_step else self.q[6] + math.copysign(grip_step, delta)
                if not self.brake_human:
                    self.policy.validate(q, v, self.q, self.v, feedback)
        self.prev_q = self.q.copy()
        self.q, self.v = q, v
        if source != self.source:
            self.source, self.segment = source, self.segment + 1
        if self.episode is None:
            return
        action = leader if source == 'human' else requested
        event = dict(event='command', step=self.step, segment_id=self.segment, host_monotonic_ns=now,
                     action_source=source, is_intervention=source == 'human', follower_measured_sdk=measured.tolist(),
                     leader_measured_sdk=leader.tolist(), action_sdk=None if action is None else action.tolist(),
                     policy_requested_sdk=None if requested is None else requested.tolist(),
                     applied_sdk=q.tolist(), velocity_sdk=v.tolist(), plan_version=self.plan,
                     hold_reason=self.reason or None, policy_plan_version=origin[0], policy_action_index=origin[1])
        self.step += 1
        return event

    def leader_tick(self, backend, q, v, measured, *, follower_gripper_torque=None, home_follower=True):
        if self.leader_target is None:
            self.leader_target = q.copy()
        if self.mode != 'HOMING':
            self.leader_v = np.zeros(6)
            self._homing_follower_speed = self._homing_leader_speed = None
        if self.mode == 'HUMAN' or self.mode == 'POLICY' and not self.d.shadow_track:
            torque = follower_gripper_torque if self.mode == 'HUMAN' and self.mit_teleop else None
            backend.send_gravity_comp(v, follower_gripper_torque=torque)
            self.leader_target = q.copy()
            return
        if self.mode == 'ARMED':
            scale = self.d.armed_kp_scale
            if scale <= 0:
                backend.send_gravity_comp(v, follower_gripper_torque=None)
                return
            if self.armed_anchor is not None:
                self.leader_target = np.clip(self.armed_anchor, self.limits.lower, self.limits.upper)
            kp = [k * scale for k in self.d.shadow_kp]
            kd = [k * scale for k in self.d.shadow_kd]
            backend.send_impedance(self.leader_target, kp, kd, None,
                                   gripper_kp=self.d.gripper_shadow_kp * scale,
                                   gripper_kd=self.d.gripper_shadow_kd * scale)
            return
        if self.mode == 'HOMING':
            _, v_l = self._homing_speeds(home_follower, getattr(backend, 'active', True))
            rest = np.clip(np.asarray(self.d.leader_rest_pose, dtype=np.float64),
                           self.policy.lower, self.policy.upper)
            q_arm, self.leader_v = acceleration_step(
                rest,
                np.clip(self.leader_target[:6], self.policy.lower, self.policy.upper),
                self.leader_v,
                dt=1 / self.d.servo_hz,
                max_velocity=v_l,
                acceleration=self.r.command_acceleration,
                lower=self.policy.lower,
                upper=self.policy.upper,
            )
            grip_inc = v_l / self.d.servo_hz
            q_grip = float(np.clip(
                self.leader_target[6] + np.clip(measured[6] - self.leader_target[6], -grip_inc, grip_inc),
                self.limits.lower[6], self.limits.upper[6],
            ))
            self.leader_target = np.r_[q_arm, q_grip]
            backend.send_impedance(self.leader_target, self.d.shadow_kp, self.d.shadow_kd, None)
            return
        if self.parked:
            desired = np.r_[self.d.leader_rest_pose, measured[6]]
            speed = min(self.r.return_zero_velocity, self.r.command_velocity,
                        self.r.max_joint_step * self.r.control_hz)
        elif self.mode == 'POLICY':
            desired = self.q
            speed = self.d.shadow_velocity
        else:
            desired = np.r_[measured[:6], self.q[6]]
            speed = self.d.align_velocity if self.mode == 'ALIGNING' else self.d.shadow_velocity
        increment = speed / self.d.servo_hz
        self.leader_target = np.clip(self.leader_target + np.clip(desired - self.leader_target, -increment, increment),
                                     self.limits.lower, self.limits.upper)
        scale = self.d.align_kp_scale if self.mode == 'ALIGNING' else 1.
        kp = [k * scale for k in self.d.shadow_kp]
        kd = [k * scale for k in self.d.shadow_kd]
        backend.send_impedance(self.leader_target, kp, kd, None)


def dual_control(config, dry_run, factory, leader_factory, pipe, name, lock, events, errors):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    memory = SharedMemory(name=name)
    state = np.ndarray((), dtype=_STATE, buffer=memory.buf)
    follower = leader = None
    failure = None
    hardware_call = False
    try:
        r, d = config.robot, config.dagger
        sdk, leader_sdk = [yaml.safe_load(Path(path).read_text())['robot'] for path in
                           (r.robot_config, d.leader_config)]
        preflight_dual(config, sdk, leader_sdk)
        ctrl = DualControl(config, JointLimits.intersection(sdk, leader_sdk))
        follower = (factory(r, dry_run, sdk, prechecked=True) if factory is SDKBackend else factory(r, dry_run, sdk))
        leader = leader_factory(config, dry_run)
        hardware_call = True
        follower.start()
        leader.start()
        hardware_call = False
        period = round(1e9 / d.servo_hz)
        divisor = d.servo_hz // r.control_hz
        tick = time.monotonic_ns()
        index = 0
        next_follower = tick
        transition = measured = deferred = settled = mit_interp = None
        feedback_paused, resume_mode = False, None
        home_follower = park_leader = False
        while True:
            now = time.monotonic_ns()
            if now >= tick:
                mit_human = ctrl.mit_teleop and ctrl.mode == 'HUMAN' and transition is None
                mit_active = ctrl.mit_all or mit_human
                hardware_call = True
                sample = leader.feedback()
                if index == 0 or mit_active:
                    measured = follower.feedback(ctrl.q)
                hardware_call = False
                if sample is not None and measured is not None and feedback_paused:
                    if ctrl.episode and transition is None:
                        ctrl.q = measured.copy()
                        ctrl.v = np.zeros(6)
                        if resume_mode == 'POLICY':
                            ctrl.change('POLICY', now)
                        elif resume_mode in ('HUMAN', 'ALIGNING', 'ARMED'):
                            ctrl.change('ALIGNING', now)
                        elif resume_mode == 'HANDING_BACK':
                            ctrl.change('HANDING_BACK', now)
                    feedback_paused, resume_mode = False, None
                if sample is not None and measured is not None and (ctrl.q is not None or index == 0):
                    lq, lv = sample
                    if index != 0 and ctrl.mode == 'ARMED' and transition is None and not deferred:
                        if ctrl.check_armed_motion(now, lq):
                            mit_human = ctrl.mit_teleop and transition is None
                            mit_interp = None
                            if mit_human and not mit_active:
                                hardware_call = True
                                measured = follower.feedback(ctrl.q)
                                hardware_call = False
                    if index == 0:
                        if deferred:
                            op, ident, args = deferred
                            if op == 'begin_episode':
                                ctrl.begin(args[0], now)
                            else:
                                ctrl.request(args[0], now)
                        opening = transition is not None and transition[0] == 'open_gripper'
                        event = ctrl.follower_tick(now, measured, lq, dry_run, leader_vel=lv,
                                                   follower_vel=follower.v, home_follower=home_follower,
                                                   open_gripper=opening, leader_active=leader.active)
                        hardware_call = True
                        if ctrl.mit_teleop and ctrl.mode == 'HUMAN' and transition is None:
                            follower.send_mit(ctrl.q, lv, d)
                            mit_interp = None
                        elif ctrl.mit_all:
                            grip_vel = float((ctrl.q[6] - ctrl.prev_q[6]) * r.control_hz)
                            mit_interp = (ctrl.prev_q.copy(), ctrl.q.copy(), np.r_[ctrl.v, grip_vel])
                            q_sub = mit_interp[0] + (mit_interp[1] - mit_interp[0]) / divisor
                            follower.send_mit(q_sub, mit_interp[2], d)
                        else:
                            follower.send(ctrl.q, ctrl.v, transition is not None and not opening)
                            mit_interp = None
                        hardware_call = False
                        if event is not None:
                            events.put_nowait(event)
                        if ctrl.episode and ctrl.step >= config.session.max_steps:
                            ctrl.episode = None
                            ctrl.change('HOLD', now, 'max_steps')
                    elif mit_human and measured is not None:
                        q_mit = ctrl.follower_mit_step(lq, lv, measured, dry_run)
                        hardware_call = True
                        follower.send_mit(q_mit, lv, d)
                        hardware_call = False
                    elif ctrl.mit_all:
                        if mit_interp is not None:
                            q_sub = mit_interp[0] + ((index + 1) / divisor) * (mit_interp[1] - mit_interp[0])
                            vel_sub = mit_interp[2]
                        else:
                            q_sub = np.clip(np.r_[measured[:6], ctrl.q[6]], ctrl.limits.lower, ctrl.limits.upper)
                            vel_sub = np.zeros(7)
                        hardware_call = True
                        follower.send_mit(q_sub, vel_sub, d)
                        hardware_call = False
                    hardware_call = True
                    ctrl.leader_tick(leader, lq, lv, measured, follower_gripper_torque=follower.tau[6],
                                     home_follower=home_follower)
                    hardware_call = False
                    if index == 0:
                        finished = False
                        if transition:
                            op, ident, deadline = transition
                            if now > deadline:
                                if op == 'open_gripper':
                                    raise TimeoutError(f'Open gripper timed out (target={ctrl.q[6]:.3f}, '
                                                       f'measured={measured[6]:.3f}, open={r.gripper_open:.3f})')
                                f_err = np.round(measured[:6], 3).tolist()
                                l_err = np.round(lq[:6] - d.leader_rest_pose, 3).tolist()
                                raise TimeoutError(f'Dual arm parking timed out (tol={r.return_zero_tolerance:.3f}, '
                                                   f'follower={f_err}, leader={l_err})')
                            if op == 'open_gripper':
                                tol = min(.06, .05 * abs(r.gripper_open - r.gripper_closed))
                                finished = (not ctrl.v.any() and abs(ctrl.q[6] - r.gripper_open) <= 1e-9
                                            and (dry_run or abs(measured[6] - r.gripper_open) <= tol))
                            elif ctrl.mode == 'HOLD' and not ctrl.v.any():
                                if park_leader:
                                    ctrl.change('HOMING', now)
                                else:
                                    finished = True
                            elif ctrl.mode == 'HOMING':
                                follower_ok = not home_follower or (
                                    max(abs(ctrl.q[:6])) <= 1e-9
                                    and (dry_run or max(abs(measured[:6])) <= r.return_zero_tolerance))
                                leader_ok = (dry_run and not d.leader_active_in_dry_run or
                                             (max(abs(ctrl.leader_target[:6] - d.leader_rest_pose)) <= 1e-9 and
                                              max(abs(lq[:6] - d.leader_rest_pose)) <= r.return_zero_tolerance))
                                at_rest = follower_ok and leader_ok and not ctrl.v.any()
                                settled = (settled or now) if at_rest else None
                                finished = settled is not None and now - settled >= 200_000_000
                                ctrl.parked = finished
                            if finished:
                                ctrl.change('HOLD', now, '' if op == 'open_gripper' else 'episode_end')
                                ctrl.buffer.cursor = 0
                        health = Health.HOMING if ctrl.mode == 'HOMING' else Health.READY
                        with lock:
                            state[()] = (measured, ctrl.q, ctrl.v, ctrl.buffer.cursor, now, len(ctrl.buffer.points),
                                         ctrl.buffer.resync, health, b'', ctrl.mode, lq, ctrl.leader_target,
                                         ctrl.segment, ctrl.reason, ctrl.step)
                        if deferred:
                            pipe.send((deferred[1], None))
                            deferred = None
                        if finished:
                            if op == 'close':
                                break
                            pipe.send((ident, ctrl.step))
                            transition = None
                elif ctrl.q is not None:
                    # A stale feedback sample pauses episode progression, but the
                    # controller process must keep sending a hold command. Exiting
                    # destroys the SDK objects, whose configured destructor can
                    # release the motor brake.
                    if not feedback_paused:
                        feedback_paused = True
                        resume_mode = ctrl.mode
                        if ctrl.episode and transition is None:
                            ctrl.change('HOLD', time.monotonic_ns(), 'feedback_stale')
                    hold_q = measured if measured is not None else follower.q
                    if hold_q is not None and (index == 0 or mit_active):
                        if ctrl.mit_all or (resume_mode == 'HUMAN' and ctrl.mit_teleop):
                            follower.send_mit(hold_q, np.zeros(7), d)
                        else:
                            follower.send(hold_q, np.zeros(6), False)
                    if leader.q is not None:
                        leader.hold_here()
                    with lock:
                        state['control_mode'] = ctrl.mode
                        state['hold_reason'] = ctrl.reason
                index = (index + 1) % divisor
                tick += period
                if tick <= time.monotonic_ns():
                    tick = time.monotonic_ns() + period
                next_follower = tick + ((-index) % divisor) * period
            if not pipe.poll(max(0, (tick - time.monotonic_ns()) / 1e9)):
                continue
            try:
                op, ident, args = pipe.recv()
            except EOFError:
                op, ident, args = 'close', None, (False, False)
            now = time.monotonic_ns()
            if op == 'open_gripper':
                ctrl.episode = None
                deferred = settled = None
                if ctrl.q is None:
                    raise RuntimeError('Robot not initialized')
                ctrl.change('HOLD', now, '')
                home_follower = park_leader = False
                timeout_s = max(10., abs(r.gripper_open - r.gripper_closed) / max(r.gripper_velocity, .1) + 5.)
                transition = op, ident, now + int(timeout_s * 1e9)
                continue
            if op in ('close', 'hold', 'home'):
                ctrl.episode = None
                deferred = settled = None
                if ctrl.q is None:
                    break
                ctrl.change('HOLD', now, 'episode_end')
                if op == 'close':
                    return_to_zero, park_leader = args
                    home_follower = return_to_zero and r.return_to_zero_on_exit
                else:
                    home_follower = park_leader = op == 'home'
                transition = op, ident, now + r.return_zero_timeout_s * 1e9
                continue
            if op in ('begin_episode', 'set_mode'):
                deferred = op, ident, args
                continue
            if op == 'reserve':
                result = None
                if ctrl.can_infer() and not deferred:
                    duration = 0 if ctrl.mode == 'HANDING_BACK' else args[0]
                    result = ctrl.buffer.reserve(now, duration), ctrl.q.copy(), measured.copy()
                    with lock:
                        state['remaining'], state['resync'] = len(ctrl.buffer.points), ctrl.buffer.resync
            elif op == 'submit':
                result = ctrl.install(*args, next_follower)
                with lock:
                    state['remaining'] = len(ctrl.buffer.points)
                    state['resync'] = ctrl.buffer.resync
                    state['control_mode'] = ctrl.mode
                    state['hold_reason'] = ctrl.reason
            else:
                raise ValueError(f'Unknown robot command {op}')
            pipe.send((ident, result))
    except BaseException as exc:
        failure = exc
    finally:
        for arm in (follower, leader):
            if arm is not None:
                try:
                    arm.stop()
                except Exception as exc:
                    logging.exception('Dual arm stop failed')
                    hardware_call = True
                    if failure is None:
                        failure = exc
        if failure is not None:
            events.cancel_join_thread()
        fault = failure is not None and (hardware_call or isinstance(failure, JointTrackingError))
        with lock:
            state['health'] = Health.FAULT if fault else Health.STOPPED
            state['reason'] = (f'{type(failure).__name__}: {failure}' if failure else '').encode()[:511]
        try:
            if failure is not None:
                try:
                    errors.send(failure)
                except Exception:
                    errors.send(RuntimeError(repr(failure)))
        finally:
            errors.close()
            pipe.close()
            memory.close()
