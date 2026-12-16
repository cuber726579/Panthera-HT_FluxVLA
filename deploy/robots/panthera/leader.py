"""Leader impedance control and simulated hand input."""
from pathlib import Path
import sys

import numpy as np

from deploy.core.trajectory import vector
from .feedback import MotorFeedback, compensation_torque


class LeaderDriver:
    def __init__(self, config, dry_run, robot):
        self.d = config.dagger
        self.l = config.dagger.leader
        self.g = self.l.gripper
        self.active = not dry_run or self.l.active_in_dry_run
        self.robot = robot
        self.monitor = MotorFeedback(config.robot.feedback_timeout_s)

    def start(self):
        if self.robot.motor_count != 6 or not 0 < self.l.motor_timeout_ms <= 500:
            raise ValueError('Invalid leader motor count or watchdog timeout')
        self.robot.set_timeout(self.l.motor_timeout_ms)
        self.robot.motor_send_cmd()

    def feedback(self):
        states = self.monitor.read(self.robot)
        if states is None:
            return None
        self.q = vector([s.position for s in states], 7, 'leader positions')
        self.v = vector([s.velocity for s in states], 7, 'leader velocities')
        return self.q, self.v

    def _compensation(self, v7):
        return compensation_torque(self.robot, v7[:6], self.l.friction_coulomb, self.l.friction_viscous,
                                   self.l.friction_vel_threshold, self.l.gravity_torque_limit)

    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.):
        if not self.active:
            return
        tau = self._compensation(self.v) if tau_ff is None else tau_ff
        g_kp = self.g.shadow_kp if gripper_kp is None else gripper_kp
        g_kd = self.g.shadow_kd if gripper_kd is None else gripper_kd
        if not self.robot.gripper_control_MIT(target7[6], 0, gripper_tau_ff, g_kp, g_kd, send=False):
            raise RuntimeError('SDK rejected leader gripper command')
        if not self.robot.pos_vel_tqe_kp_kd(target7[:6], np.zeros(6), tau, kp, kd):
            raise RuntimeError('SDK rejected leader joint command')

    def send_gravity_comp(self, v7, *, follower_gripper_torque=None):
        if self.active:
            gripper_tau = 0.
            g = self.g
            if follower_gripper_torque is not None and g.force_feedback > 0:
                friction = float(np.asarray(self.robot.get_friction_compensation(
                    v7[6], g.friction_coulomb, g.friction_viscous, g.vel_threshold)).item())
                gripper_tau = float(np.clip(
                    friction - float(follower_gripper_torque) * g.force_feedback,
                    -g.torque_limit, g.torque_limit))
            self.send_impedance(np.r_[np.zeros(6), g.spring_pos], np.zeros(6), np.zeros(6),
                                self._compensation(v7), gripper_kp=g.spring_kp,
                                gripper_kd=g.spring_kd, gripper_tau_ff=gripper_tau)

    def hold_here(self):
        self.send_impedance(self.q, self.d.shadow.kp, self.d.shadow.kd)

    def stop(self):
        if self.active:
            self.robot.set_stop()


class SDKLeaderBackend(LeaderDriver):
    def __init__(self, config, dry_run):
        sys.path.insert(0, str(Path(config.robot.driver['sdk_root']) / 'panthera_python/scripts'))
        from Panthera_lib import Panthera
        super().__init__(config, dry_run, Panthera(config.dagger.leader.config))


class SimulatedLeaderBackend:
    """A callable hand(tick) may impose an absolute seven-joint pose on any servo tick."""
    def __init__(self, config, dry_run, hand=None):
        self.r, self.d, self.hand = config.robot, config.dagger, hand
        self.active = not dry_run or self.d.leader.active_in_dry_run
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
        return self.q.copy(), (self.q - previous) * self.r.servo_hz

    def send_impedance(self, target7, kp, kd, tau_ff=None, *, gripper_kp=None, gripper_kd=None, gripper_tau_ff=0.):
        self.target = target7.copy()

    def send_gravity_comp(self, v7, *, follower_gripper_torque=None):
        self.target = None

    def hold_here(self):
        self.target = self.q.copy()

    def stop(self):
        self.target = None
