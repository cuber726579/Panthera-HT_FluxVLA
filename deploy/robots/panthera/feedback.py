import time

import numpy as np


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
            return None
        return states if np.all(stamps > 0) else None


def compensation_torque(robot, v_arm, coulomb, viscous, vel_threshold, torque_limit):
    friction = robot.get_friction_compensation(v_arm, coulomb, viscous, vel_threshold)
    limit = np.asarray(torque_limit)
    return np.clip(robot.get_Gravity() + np.asarray(friction), -limit, limit)
