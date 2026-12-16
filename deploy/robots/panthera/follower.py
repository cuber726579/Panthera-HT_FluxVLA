"""Panthera follower. Physical commands are disabled in read-only mode."""
from pathlib import Path
import sys

import numpy as np

from deploy.core.trajectory import vector
from .feedback import MotorFeedback, compensation_torque
from .preflight import preflight


class FollowerDriver:
    def __init__(self, config, dry_run, robot):
        self.config, self.dry_run, self.robot = config, dry_run, robot
        self.monitor = MotorFeedback(config.feedback_timeout_s)
        self.q = None
        self.v = np.zeros(7)
        self.tau = np.zeros(7)

    def start(self):
        if self.robot.motor_count != 6:
            raise ValueError('Expected six arm motors')
        if not self.dry_run:
            self.robot.set_timeout(self.config.driver['motor_timeout_ms'])
            self.robot.motor_send_cmd()

    def feedback(self, last_target):
        states = self.monitor.read(self.robot)
        if states is not None:
            self.v = vector([getattr(s, 'velocity', 0.) for s in states], 7, 'follower velocities')
            self.tau = vector([getattr(s, 'torque', 0.) for s in states], 7, 'follower torques')
            self.q = vector([s.position for s in states], 7, 'motor feedback')
            return self.q.copy()

    def send_pos_vel(self, target, velocity, homing):
        if self.dry_run:
            return
        drv = self.config.driver
        if not self.robot.Joint_Pos_Vel(target[:6], velocity, drv['max_torque'], iswait=False):
            raise RuntimeError('SDK rejected joint command')
        if not self.robot.gripper_control(target[6], 0. if homing else drv['gripper_velocity'], drv['gripper_torque']):
            raise RuntimeError('SDK rejected gripper command')

    def send_mit(self, target7, vel7, mit):
        if self.dry_run:
            return
        tau = compensation_torque(self.robot, self.v[:6], mit.friction_coulomb, mit.friction_viscous,
                                  mit.friction_vel_threshold, mit.gravity_torque_limit)
        kp, kd = mit.gripper_kp, mit.gripper_kd
        grip_pos, grip_vel = float(target7[6]), float(vel7[6])
        if kp > 0 and self.q is not None:
            delta = mit.gripper_torque / kp
            clamped = float(np.clip(grip_pos, self.q[6] - delta, self.q[6] + delta))
            if clamped != grip_pos:
                # Match measured velocity when moving toward target so kd does not brake
                # free motion; zero velocity when stalled on an object or reversing.
                grip_vel = float(self.v[6]) if (clamped - self.q[6]) * self.v[6] > 0 else 0.
                grip_pos = clamped
        if not self.robot.gripper_control_MIT(grip_pos, grip_vel, 0., kp, kd, send=False):
            raise RuntimeError('SDK rejected follower gripper MIT command')
        if not self.robot.pos_vel_tqe_kp_kd(
                target7[:6], vel7[:6], tau, list(mit.kp), list(mit.kd)):
            raise RuntimeError('SDK rejected follower joint MIT command')

    def stop(self):
        if not self.dry_run:
            self.robot.set_stop()


class SDKBackend(FollowerDriver):
    def __init__(self, config, dry_run, sdk, *, prechecked=False):
        if not prechecked:
            preflight(config, sdk)
        sys.path.insert(0, str(Path(config.driver['sdk_root']) / 'panthera_python/scripts'))
        from Panthera_lib import Panthera
        super().__init__(config, dry_run, Panthera(config.driver['robot_config']))


class SimulatedBackend:
    def __init__(self, config, dry_run, sdk):
        self.initial = np.r_[np.zeros(6), config.gripper.closed]
        self.v = np.zeros(7)
        self.tau = np.zeros(7)

    def start(self):
        pass

    def feedback(self, last_target):
        return self.initial.copy() if last_target is None else last_target.copy()

    def send_pos_vel(self, target, velocity, homing):
        pass

    def send_mit(self, target7, vel7, mit):
        pass

    def stop(self):
        pass
