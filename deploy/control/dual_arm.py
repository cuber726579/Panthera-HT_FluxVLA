"""DAgger policy, alignment, intervention, handback, hold and synchronized homing."""
import logging
import time

import numpy as np

from deploy.core.types import ArmState, COMMAND, ControlHealth as Health
from deploy.core.trajectory import JointTrackingError, TeleopProjector, acceleration_step, braking_speed
from .controller import FollowerControl


class DualArmController(FollowerControl):
    def __init__(self, config, limits, follower=None, leader=None, dry_run=False, spec=None):
        super().__init__(config, limits, follower, dry_run, spec)
        self.leader, self.d = leader, config.dagger
        self.servo_hz = self.r.servo_hz
        self.human = TeleopProjector(self.r, self.d, limits, self.n, self.spec.gripper_dof)
        self.leader_target = self.resume_mode = self.lq = None
        self.park_leader = False
        self.leader_v = np.zeros(self.n)
        self._homing_follower_speed = self._homing_leader_speed = None
        self.episode = None
        self.mode, self.reason = 'HOLD', ''
        self.step = self.segment = 0
        self.grab_since = self.diverged_since = None
        self.brake_human = False
        self.origins = {}
        self.source = None
        self.entered = 0
        self.parked = False
        self.mit_teleop = self.r.control_mode in ('mit', 'mit_all')
        self._was_mit_human = False

    def change(self, mode, now, reason=''):
        if self.mode == 'HUMAN':
            self.brake_human = True
        self.buffer.clear()
        self.mode, self.reason, self.entered = mode, reason, now
        self.grab_since = self.diverged_since = None
        self.leader_v = np.zeros(self.n)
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
        elif event == 'handback' and self.episode == 'dagger' and self.mode in ('ALIGNING', 'HUMAN'):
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
        grip = feedback[self.n:] if self.q is None else self.q[self.n:]
        self.q = np.clip(np.r_[feedback[:self.n], grip], self.limits.lower, self.limits.upper)
        fv = np.zeros(self.n) if follower_vel is None else np.asarray(follower_vel[:self.n], dtype=np.float64)
        dt, acc = self.human.dt, self.human.acceleration
        lo = np.maximum(-self.human.velocity, -braking_speed(self.q[:self.n] - self.limits.lower[:self.n], dt, acc))
        hi = np.minimum(self.human.velocity, braking_speed(self.limits.upper[:self.n] - self.q[:self.n], dt, acc))
        self.v = np.clip(fv, lo, np.maximum(lo, hi))

    def follower_mit_step(self, leader, leader_vel, measured, dry_run):
        q = np.clip(leader, self.limits.lower, self.limits.upper)
        if not dry_run:
            error = float(np.max(abs(q[:self.n] - measured[:self.n])))
            if error > self.d.teleop.tracking_error:
                raise JointTrackingError(f'Human joint tracking error {error:.3f} rad exceeds '
                                         f'{self.d.teleop.tracking_error} rad')
        self.q = q
        self.v = np.zeros(self.n) if leader_vel is None else np.asarray(leader_vel[:self.n], dtype=np.float64).copy()
        self._was_mit_human = True
        return q

    def _homing_speeds(self, home_follower, leader_active=True):
        if self._homing_follower_speed is not None and self._homing_leader_speed is not None:
            return self._homing_follower_speed, self._homing_leader_speed
        m = self.r.motion
        v_home = min(self.r.homing.velocity, m.command_velocity, m.max_joint_step * self.r.control_hz)
        v_f = v_l = v_home
        if home_follower and leader_active and self.q is not None and self.leader_target is not None:
            d_f = float(np.max(np.abs(self.q[:self.n])))
            d_l = float(np.max(np.abs(self.leader_target[:self.n] - self.d.leader.rest_pose)))
            if d_f > 1e-6 and d_l > 1e-6:
                if d_l < d_f:
                    v_l = v_home * (d_l / d_f)
                elif d_f < d_l:
                    v_f = v_home * (d_f / d_l)
        self._homing_follower_speed, self._homing_leader_speed = v_f, v_l
        return v_f, v_l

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
        if (self.mode == 'POLICY' and self.d.auto_takeover.enabled and self.d.shadow.enabled
                and self.leader_target is not None):
            grabbed = max(abs(leader[:self.n] - self.leader_target[:self.n])) > self.d.auto_takeover.grab_threshold_rad
            self.grab_since = (self.grab_since or now) if grabbed else None
            if self.grab_since is not None and now - self.grab_since >= self.d.auto_takeover.grab_time_s * 1e9:
                self.change('ALIGNING', now)
        if self.mode == 'POLICY':
            due = self.buffer.points[0][0] if self.buffer.points else None
            q, v = self.buffer.step(now, self.q, self.v, feedback)
            requested = self.buffer.requested_sdk
            if requested is not None:
                origin = self.origins.pop(due)
            source = 'policy' if requested is not None else 'braking'
        if (self.mode == 'ALIGNING' and self.source == 'aligning' and not self.v.any()
                and now - self.entered < self.d.align.timeout_s * 1e9
                and max(abs(leader[:self.n] - measured[:self.n])) <= self.d.align.tolerance_rad):
            self.mode = 'HUMAN'
        if self.mode == 'HUMAN':
            if self.mit_teleop:
                q = self.follower_mit_step(leader, leader_vel, measured, dry_run)
                v = self.v
            else:
                q, v = self.human.project(leader, self.q, self.v)
                error = max(np.max(abs(target[:self.n] - feedback[:self.n])) for target in (self.q, q))
                if error > self.d.teleop.tracking_error:
                    raise JointTrackingError(f'Human joint tracking error {error:.3f} rad exceeds '
                                             f'{self.d.teleop.tracking_error} rad')
            diverged = max(abs(leader[:self.n] - q[:self.n])) > self.d.teleop.divergence_limit_rad
            self.diverged_since = (self.diverged_since or now) if diverged else None
            if self.diverged_since is not None and now - self.diverged_since >= self.d.teleop.divergence_time_s * 1e9:
                self.change('HOLD', now, 'divergence')
            source = 'human'
        if self.mode in ('ALIGNING', 'HANDING_BACK', 'HOLD', 'HOMING'):
            if self._was_mit_human:
                self._rebase_from_mit(feedback, follower_vel)
            q, v = (self.q, self.v) if self.mode == 'HOMING' else self.brake()
            source = 'braking' if v.any() or self.mode == 'HANDING_BACK' else self.mode.lower()
            if self.mode == 'ALIGNING':
                if now - self.entered >= self.d.align.timeout_s * 1e9:
                    diff = leader[:self.n] - measured[:self.n]
                    logging.warning('Align timed out (tol=%.3f rad, max=%.3f rad, L-F=%s)',
                                    self.d.align.tolerance_rad, float(np.max(np.abs(diff))),
                                    np.round(diff, 3).tolist())
                    self.change('HOLD', now, 'align_timeout')
                    source = 'hold'
            elif self.mode == 'HOMING' and home_follower:
                v_f, _ = self._homing_speeds(home_follower, leader_active)
                q = self.q.copy()
                q[:self.n], v = acceleration_step(np.zeros(self.n), self.q[:self.n], self.v, dt=1/self.r.control_hz,
                    max_velocity=v_f,
                    acceleration=self.r.motion.command_acceleration, lower=self.policy.lower, upper=self.policy.upper)
                self.policy.validate(q, v, self.q, self.v, feedback)
            elif self.mode == 'HOLD' and open_gripper:
                q = q.copy()
                self.open_gripper(q)
                if not self.brake_human:
                    self.policy.validate(q, v, self.q, self.v, feedback)
        self.prev_q = self.q.copy()
        self.q, self.v = q, v
        if source != self.source:
            self.source, self.segment = source, self.segment + 1
        if self.episode is None:
            return
        action = leader if source == 'human' else requested
        event = dict(event=COMMAND, step=self.step, segment_id=self.segment, host_monotonic_ns=now,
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
            self.leader_v = np.zeros(self.n)
            self._homing_follower_speed = self._homing_leader_speed = None
        if self.mode == 'HUMAN' or self.mode == 'POLICY' and not self.d.shadow.enabled:
            torque = follower_gripper_torque if self.mode == 'HUMAN' and self.mit_teleop else None
            backend.send_gravity_comp(v, follower_gripper_torque=torque)
            self.leader_target = q.copy()
            return
        if self.mode == 'HOMING':
            _, v_l = self._homing_speeds(home_follower, getattr(backend, 'active', True))
            rest = np.clip(np.asarray(self.d.leader.rest_pose, dtype=np.float64),
                           self.policy.lower, self.policy.upper)
            q_arm, self.leader_v = acceleration_step(
                rest,
                np.clip(self.leader_target[:self.n], self.policy.lower, self.policy.upper),
                self.leader_v,
                dt=1 / self.r.servo_hz,
                max_velocity=v_l,
                acceleration=self.r.motion.command_acceleration,
                lower=self.policy.lower,
                upper=self.policy.upper,
            )
            grip_inc = v_l / self.r.servo_hz
            q_grip = np.clip(
                self.leader_target[self.n:] + np.clip(measured[self.n:] - self.leader_target[self.n:], -grip_inc, grip_inc),
                self.limits.lower[self.n:], self.limits.upper[self.n:],
            )
            self.leader_target = np.r_[q_arm, q_grip]
            backend.send_impedance(self.leader_target, self.d.shadow.kp, self.d.shadow.kd, None)
            return
        if self.parked:
            m = self.r.motion
            desired = np.r_[self.d.leader.rest_pose, measured[self.n:]]
            speed = min(self.r.homing.velocity, m.command_velocity, m.max_joint_step * self.r.control_hz)
        elif self.mode == 'POLICY':
            desired = self.q
            speed = self.d.shadow.velocity
        else:
            desired = np.r_[measured[:self.n], self.q[self.n:]]
            speed = self.d.align.velocity if self.mode == 'ALIGNING' else self.d.shadow.velocity
        increment = speed / self.r.servo_hz
        self.leader_target = np.clip(self.leader_target + np.clip(desired - self.leader_target, -increment, increment),
                                     self.limits.lower, self.limits.upper)
        scale = self.d.align.kp_scale if self.mode == 'ALIGNING' else 1.
        kp = [k * scale for k in self.d.shadow.kp]
        kd = [k * scale for k in self.d.shadow.kd]
        backend.send_impedance(self.leader_target, kp, kd, None)

    @property
    def transition_result(self):
        return self.step

    def start(self):
        self.follower.start()
        self.leader.start()

    def stop(self):
        try:
            self.follower.stop()
        finally:
            self.leader.stop()

    @property
    def human_mit(self):
        return self.mit_teleop and self.mode == 'HUMAN' and not self.transition

    @property
    def needs_substep_feedback(self):
        return self.mit_all or self.human_mit or self.stale and self.resume_mode == 'HUMAN' and self.mit_teleop

    def poll_feedback(self, is_control_tick):
        sample = self.leader.feedback()
        if is_control_tick or self.needs_substep_feedback:
            self.read_follower()
        if sample is None or self.measured is None or self.q is None and not is_control_tick:
            return False
        self.lq, self.lv = (sample.q, sample.v) if isinstance(sample, ArmState) else sample
        if self.stale:
            if self.episode and not self.transition:
                self.q, self.v = self.measured.copy(), np.zeros(self.n)
                if self.resume_mode in ('POLICY', 'HUMAN', 'ALIGNING', 'HANDING_BACK'):
                    mode = 'ALIGNING' if self.resume_mode == 'HUMAN' else self.resume_mode
                    self.change(mode, time.monotonic_ns())
            self.stale, self.resume_mode = False, None
        return True

    def on_stale_feedback(self, is_control_tick):
        if not self.stale:
            self.stale, self.resume_mode = True, self.mode
            self.interpolation = None
            if self.episode and not self.transition:
                self.change('HOLD', time.monotonic_ns(), 'feedback_stale')
        if self.needs_substep_feedback:
            self.follower.send_mit(self.last_measured, self.zero, self.mit)
        elif is_control_tick:
            self.send_position(self.last_measured, self.zero[:self.n], False)
        if getattr(self.leader, 'q', None) is not None:
            self.leader.hold_here()

    def step_control(self, now):
        return self.follower_tick(now, self.measured, self.lq, self.dry_run, leader_vel=self.lv,
                                  follower_vel=self.follower_v, home_follower=self.home_follower,
                                  open_gripper=self.transition == 'open_gripper', leader_active=self.leader.active)

    def step_servo(self, sub_index, divisor):
        if self.human_mit:
            if sub_index:
                self.follower_mit_step(self.lq, self.lv, self.measured, self.dry_run)
            self.follower.send_mit(self.q, self.lv, self.mit)
            self.interpolation = None
        else:
            self.send_reference(sub_index, divisor)
        torque = self.tau[self.n] if self.spec.gripper_dof else None
        self.leader_tick(self.leader, self.lq, self.lv, self.measured,
                         follower_gripper_torque=torque, home_follower=self.home_follower)

    def finish_tick(self, now):
        if self.episode and self.step >= self.buffer.max_steps:
            self.episode = None
            self.change('HOLD', now, 'max_steps')
        finished = False
        if self.transition:
            finished = self._transition_done(now)
            if finished:
                self.change('HOLD', now, '' if self.transition == 'open_gripper' else 'episode_end')
                self.buffer.cursor = 0
                self.transition = None
        self.health = Health.HOMING if self.mode == 'HOMING' else Health.READY
        return finished

    def _transition_done(self, now):
        arm = slice(self.n)
        rest = self.d.leader.rest_pose
        tol = self.r.homing.tolerance
        if now > self.deadline:
            if self.transition == 'open_gripper':
                raise TimeoutError(f'Open gripper timed out (target={self.q[self.n:]}, '
                                   f'measured={self.measured[self.n:]}, open={self.r.gripper.open})')
            f_err = np.round(self.measured[arm], 3).tolist()
            l_err = np.round(self.lq[arm] - rest, 3).tolist()
            raise TimeoutError(f'Dual arm parking timed out (tol={tol:.3f}, follower={f_err}, leader={l_err})')
        if self.transition == 'open_gripper':
            return self.opened()
        if self.mode == 'HOLD' and not self.v.any():
            if not self.park_leader:
                return True
            self.change('HOMING', now)
        elif self.mode == 'HOMING':
            follower_ok = not self.home_follower or (
                max(abs(self.q[arm])) <= 1e-9 and (self.dry_run or max(abs(self.measured[arm])) <= tol))
            leader_ok = (self.dry_run and not self.d.leader.active_in_dry_run or
                         max(abs(self.leader_target[arm] - rest)) <= 1e-9 and max(abs(self.lq[arm] - rest)) <= tol)
            self.parked = self.at_rest(now, follower_ok and leader_ok and not self.v.any())
            return self.parked
        return False

    def snapshot(self, now):
        return dict(**super().snapshot(now), leader_measured=self.lq,
                    leader_target=self.leader_target, segment_id=self.segment)

    def handle_rpc(self, op, args, now, next_tick):
        if op in ('close', 'hold', 'home', 'open_gripper'):
            if op == 'open_gripper' and self.q is None:
                raise RuntimeError('Robot not initialized')
            self.episode = None
            self.transition_to(op, args, now)
            self.park_leader = args[1] if op == 'close' else op == 'home'
            self.change('HOLD', now, '' if op == 'open_gripper' else 'episode_end')
        elif op == 'begin_episode':
            self.begin(args[0], now)
        elif op == 'set_mode':
            self.request(args[0], now)
        elif op == 'reserve':
            if self.can_infer() and not self.stale:
                duration = 0 if self.mode == 'HANDING_BACK' else args[0]
                return self.buffer.reserve(now, duration), self.q.copy(), self.measured.copy()
        elif op == 'submit':
            return not self.stale and self.install(*args, next_tick)
        else:
            raise ValueError(f'Unknown robot command {op}')
