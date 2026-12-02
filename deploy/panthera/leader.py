"""Leader impedance control, per-motor feedback monitoring, and simulated hand input."""
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Protocol

import numpy as np

from .trajectory import vector


@dataclass(frozen=True)
class JointLimits:
    lower: np.ndarray
    upper: np.ndarray

    @classmethod
    def intersection(cls, *arms):
        def bounds(arm, side):
            return np.r_[vector(arm['joint_limits'][side], 6, side), arm['gripper_limits'][side]]
        lower = np.maximum.reduce([bounds(a, 'lower') for a in arms])
        upper = np.minimum.reduce([bounds(a, 'upper') for a in arms])
        if not np.all(np.isfinite(lower) & np.isfinite(upper) & (lower < upper)):
            raise ValueError('Empty or invalid joint limit intersection')
        return cls(lower, upper)


class MotorFeedback:
    def __init__(self, timeout):
        self.timeout = min(.5, timeout)
        self.stamps = np.zeros(7)
        self.updated = np.full(7, time.monotonic())

    def read(self, robot):
        robot.send_get_motor_state_cmd()
        robot.motor_send_cmd()
        states = robot.get_current_state() + [robot.get_current_state_gripper()]
        if len(states) != 7 or any(s.fault for s in states):
            raise RuntimeError(f'Motor fault or missing motor: {[s.fault for s in states]}')
        stamps = np.array([s.time for s in states])
        now = time.monotonic()
        self.updated[(stamps > 0) & (stamps != self.stamps)] = now
        self.stamps = stamps
        if np.any(now - self.updated > self.timeout):
            raise TimeoutError('Motor feedback stopped updating')
        return states if np.all(stamps > 0) else None


class LeaderBackend(Protocol):
    def start(self): ...
    def feedback(self): ...
    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.): ...
    def send_gravity_comp(self, v7, *, follower_gripper_torque=None): ...
    def hold_here(self): ...
    def stop(self): ...


class LeaderDriver:
    def __init__(self, config, dry_run, robot):
        self.d = config.dagger
        self.active = not dry_run or self.d.leader_active_in_dry_run
        self.robot = robot
        self.monitor = MotorFeedback(config.robot.feedback_timeout_s)

    def start(self):
        if self.robot.motor_count != 6 or not 0 < self.d.leader_motor_timeout_ms <= 500:
            raise ValueError('Invalid leader motor count or watchdog timeout')
        self.robot.set_timeout(self.d.leader_motor_timeout_ms)
        self.robot.motor_send_cmd()

    def feedback(self):
        states = self.monitor.read(self.robot)
        if states is None:
            return None
        self.q = vector([s.position for s in states], 7, 'leader positions')
        self.v = vector([s.velocity for s in states], 7, 'leader velocities')
        return self.q, self.v

    def _compensation(self, v7):
        d = self.d
        friction = self.robot.get_friction_compensation(v7[:6], d.friction_coulomb, d.friction_viscous,
                                                        d.friction_vel_threshold)
        limit = np.asarray(d.gravity_torque_limit)
        return np.clip(self.robot.get_Gravity() + np.asarray(friction), -limit, limit)

    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.):
        if not self.active:
            return
        tau = self._compensation(self.v) if tau_ff is None else tau_ff
        g_kp = self.d.gripper_shadow_kp if gripper_kp is None else gripper_kp
        g_kd = self.d.gripper_shadow_kd if gripper_kd is None else gripper_kd
        if not self.robot.gripper_control_MIT(target7[6], 0, gripper_tau_ff, g_kp, g_kd, send=False):
            raise RuntimeError('SDK rejected leader gripper command')
        if not self.robot.pos_vel_tqe_kp_kd(target7[:6], np.zeros(6), tau, kp, kd):
            raise RuntimeError('SDK rejected leader joint command')

    def send_gravity_comp(self, v7, *, follower_gripper_torque=None):
        if self.active:
            gripper_tau = 0.
            d = self.d
            if follower_gripper_torque is not None and d.leader_gripper_force_feedback > 0:
                friction = float(np.asarray(self.robot.get_friction_compensation(
                    v7[6], d.leader_gripper_friction_coulomb, d.leader_gripper_friction_viscous,
                    d.leader_gripper_vel_threshold)).item())
                gripper_tau = float(np.clip(
                    friction - float(follower_gripper_torque) * d.leader_gripper_force_feedback,
                    -d.leader_gripper_torque_limit, d.leader_gripper_torque_limit))
            self.send_impedance(np.r_[np.zeros(6), d.gripper_spring_pos], np.zeros(6), np.zeros(6),
                                self._compensation(v7), gripper_kp=d.gripper_spring_kp,
                                gripper_kd=d.gripper_spring_kd, gripper_tau_ff=gripper_tau)

    def hold_here(self):
        self.send_impedance(self.q, self.d.shadow_kp, self.d.shadow_kd)

    def stop(self):
        if self.active:
            self.robot.set_stop()


class SDKLeaderBackend(LeaderDriver):
    def __init__(self, config, dry_run):
        sys.path.insert(0, str(Path(config.robot.sdk_root) / 'panthera_python/scripts'))
        from Panthera_lib import Panthera
        super().__init__(config, dry_run, Panthera(config.dagger.leader_config))


class SimulatedLeaderBackend:
    """A callable hand(tick) may impose an absolute seven-joint pose on any servo tick."""
    def __init__(self, config, dry_run, hand=None):
        self.d, self.hand = config.dagger, hand
        self.active = not dry_run or self.d.leader_active_in_dry_run
        self.q = np.zeros(7)
        self.target = None
        self.tick = 0

    def start(self):
        pass

    def feedback(self):
        previous = self.q.copy()
        hand = self.hand(self.tick) if self.hand else None
        if hand is not None:
            self.q = vector(hand, 7, 'simulated hand').copy()
        elif self.target is not None and self.active:
            self.q += .5 * (self.target - self.q)
        self.tick += 1
        return self.q.copy(), (self.q - previous) * self.d.servo_hz

    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.):
        self.target = target7.copy()

    def send_gravity_comp(self, v7, *, follower_gripper_torque=None):
        self.target = None

    def hold_here(self):
        self.target = self.q.copy()

    def stop(self):
        self.target = None
