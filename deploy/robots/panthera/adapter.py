"""Panthera SDK file validation and child-process backend construction."""
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import yaml

from deploy.core.types import JointLimits, RobotSpec
from .follower import SDKBackend, SimulatedBackend
from .leader import SDKLeaderBackend, SimulatedLeaderBackend
from .preflight import motor_parameters, preflight, preflight_dual, serial_ids

PANTHERA_DRIVER_DEFAULTS = dict(
    sdk_root='${ROOT}/../Panthera-HT_SDK',
    robot_config='${SDK_ROOT}/panthera_python/robot_param/Follower.yaml',
    motor_timeout_ms=500,
    max_torque=[21., 36., 36., 21., 10., 10.],
    gripper_torque=.5,
    gripper_velocity=.5,
)


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _has_gripper(sdk, robot_config):
    if 'gripper_installed' in sdk:
        return sdk['gripper_installed']
    # The legacy SDK assigns the last configured motor to the gripper.
    if not sdk.get('param_file') or not sdk.get('gripper_limits'):
        return False
    motors = yaml.safe_load((robot_config.parent / sdk['param_file']).read_text())['robot']
    boards = motors['CANboard'].values()
    if (len(boards) != motors['CANboard_num'] or
            any(len(board['CANport']) != board['CANport_num'] for board in boards)):
        return False
    ports = [port for board in boards for port in board['CANport'].values()]
    return (all(port['motor_num'] == len(port['motor']) for port in ports)
            and sum(port['motor_num'] for port in ports) == 7)


def _sdk(path):
    return yaml.safe_load(Path(path).read_text())['robot']


class PantheraAdapter:
    robot_type = 'panthera'

    def spec(self, robot):
        return RobotSpec()

    def default_driver(self):
        return deepcopy(PANTHERA_DRIVER_DEFAULTS)

    def resolve_paths(self, robot_data, dagger_data, variables, overridden, resolve_path, *, root):
        drv = robot_data['driver']
        sdk = resolve_path(drv['sdk_root'], variables)
        sibling = root.parent / 'Panthera-HT_SDK'
        if ('robot.driver.sdk_root' not in overridden
                and not Path(sdk).exists() and sibling.exists()):
            sdk = str(sibling.resolve())
        variables['SDK_ROOT'] = drv['sdk_root'] = sdk
        drv['robot_config'] = resolve_path(drv['robot_config'], variables)
        leader = dagger_data.get('leader')
        if isinstance(leader, dict) and leader.get('config'):
            leader['config'] = resolve_path(leader['config'], variables)

    def describe(self, robot):
        return robot.driver['robot_config']

    def load_limits(self, robot, dagger):
        arms = [_sdk(robot.driver['robot_config'])]
        if dagger.enabled:
            arms.append(_sdk(dagger.leader.config))
        return JointLimits.intersection(*arms)

    def preflight(self, robot, dagger):
        if dagger.enabled:
            preflight_dual(SimpleNamespace(robot=robot, dagger=dagger),
                           _sdk(robot.driver['robot_config']), _sdk(dagger.leader.config))
        elif not robot.simulated:
            preflight(robot, _sdk(robot.driver['robot_config']))

    def create_follower(self, robot, dry_run):
        sdk = _sdk(robot.driver['robot_config'])
        if robot.simulated:
            return SimulatedBackend(robot, dry_run, sdk)
        return SDKBackend(robot, dry_run, sdk, prechecked=True)

    def create_custom_follower(self, factory, robot, dry_run):
        return factory(robot, dry_run, _sdk(robot.driver['robot_config']))

    def create_leader(self, robot, dagger, dry_run):
        factory = SimulatedLeaderBackend if dagger.leader.simulated else SDKLeaderBackend
        return factory(SimpleNamespace(robot=robot, dagger=dagger), dry_run)

    def validate(self, r, dagger):
        drv = r.driver
        unknown = set(drv) - set(PANTHERA_DRIVER_DEFAULTS)
        if unknown:
            raise ValueError(f'Unknown Panthera robot.driver options: {sorted(unknown)}')
        if (type(drv['motor_timeout_ms']) is not int or not 2000/r.control_hz < drv['motor_timeout_ms'] <= 32760
                or not _positive(drv['gripper_velocity']) or not _positive(drv['gripper_torque'])):
            raise ValueError('Invalid Panthera motor configuration')
        sdk = _sdk(drv['robot_config'])
        if not _has_gripper(sdk, Path(drv['robot_config'])):
            raise ValueError('Panthera policy requires a gripper')
        for key in ['max_torque', 'velocity_limits', 'acceleration_limits']:
            if len(sdk[key]) != 6 or not all(_positive(x) for x in sdk[key]):
                raise ValueError(f'Invalid SDK {key}')
        limits = sdk['joint_limits']
        if (any(len(limits[k]) != 6 for k in ('lower', 'upper')) or
                not all(math.isfinite(lo) and math.isfinite(hi) and lo <= 0 <= hi and lo < hi
                        for lo, hi in zip(limits['lower'], limits['upper']))):
            raise ValueError('Zero must be reachable within SDK joint limits')
        if (not isinstance(drv['max_torque'], list) or len(drv['max_torque']) != 6
                or any(not _positive(v) or v > m for v, m in zip(drv['max_torque'], sdk['max_torque']))
                or r.motion.command_velocity > min(sdk['velocity_limits'])
                or r.motion.command_acceleration > min(sdk['acceleration_limits'])):
            raise ValueError('Command exceeds SDK torque, velocity or acceleration limit')
        lo, hi = (sdk['gripper_limits'][k] for k in ('lower', 'upper'))
        g, cal = r.gripper, r.calibration
        if not (lo <= g.closed <= hi and lo <= g.open <= hi and g.closed != g.open):
            raise ValueError('Invalid gripper calibration')
        if len(cal.joint_signs) != 6 or set(cal.joint_signs) - {-1, 1} or len(cal.joint_offsets) != 6:
            raise ValueError('Invalid joint calibration')
        for gains in (r.mit.kp, r.mit.kd, r.mit.gravity_torque_limit,
                      r.mit.friction_coulomb, r.mit.friction_viscous):
            if len(gains) != 6 or min(gains) < 0:
                raise ValueError('Expected six nonnegative MIT gains')
        if (min(r.mit.gripper_torque, r.mit.friction_vel_threshold) <= 0
                or min(r.mit.gripper_kp, r.mit.gripper_kd) < 0
                or any(v > m for v, m in zip(r.mit.gravity_torque_limit, sdk['max_torque']))):
            raise ValueError('Invalid robot MIT gripper, friction or gravity torque parameter')
        if dagger.enabled:
            self._validate_dual(dagger, r, sdk)

    @staticmethod
    def _validate_dual(d, robot, follower):
        ld, lg, sh, al, tl, at, tr = (
            d.leader, d.leader.gripper, d.shadow, d.align, d.teleop, d.auto_takeover, d.trigger)
        leader = _sdk(ld.config)
        if any(len(leader['joint_limits'][side]) != 6 for side in ('lower', 'upper')):
            raise ValueError('Invalid leader joint limits')
        limits = JointLimits.intersection(follower, leader)
        ids = [serial_ids(motor_parameters(path, sdk)) for path, sdk in
               [(ld.config, leader), (robot.driver['robot_config'], follower)]]
        if any(len(x) != 1 or min(x) < 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError('Expected distinct leader and follower serial_id')
        if (len(ld.rest_pose) != 6 or
                not all(lo <= min(0, q) and max(0, q) <= hi for lo, hi, q in
                        zip(limits.lower, limits.upper, ld.rest_pose))):
            raise ValueError('Zero and leader.rest_pose must lie inside joint intersection')
        if robot.control_hz != 30 or not 0 < ld.motor_timeout_ms <= 500:
            raise ValueError('Invalid control_hz or leader.motor_timeout_ms')
        if (tr.backend not in ('keyboard', 'evdev', 'none')
                or tr.mode not in ('toggle', 'hold') or not tr.key.strip()
                or tr.backend == 'evdev' and not tr.device.strip()):
            raise ValueError('Invalid trigger configuration')
        for gains in (sh.kp, sh.kd, ld.friction_coulomb, ld.friction_viscous, ld.gravity_torque_limit):
            if len(gains) != 6 or min(gains) < 0:
                raise ValueError('Expected six nonnegative gains')
        for key in ('velocity_limits', 'acceleration_limits', 'max_torque'):
            if len(leader[key]) != 6 or not all(_positive(v) for v in leader[key]):
                raise ValueError(f'Invalid leader SDK {key}')
        if (not _has_gripper(leader, Path(ld.config)) or not leader['gripper_limits']['lower'] <=
                lg.spring_pos <= leader['gripper_limits']['upper']
                or min(lg.shadow_kp, lg.shadow_kd, lg.spring_kp, lg.spring_kd) < 0):
            raise ValueError('Invalid leader gripper configuration')
        g = robot.gripper
        if not (limits.lower[6] <= min(g.closed, g.open) and max(g.closed, g.open) <= limits.upper[6]):
            raise ValueError('Gripper calibration outside dual arm intersection')
        if tr.backend == 'keyboard' and tr.mode == 'hold':
            raise ValueError('Hold requires evdev key-release events; use keyboard with toggle')
        if (min(sh.velocity, al.velocity, al.tolerance_rad, al.timeout_s,
                tl.velocity, tl.acceleration, tl.tracking_error, tl.divergence_limit_rad,
                tl.divergence_time_s, at.grab_threshold_rad, at.grab_time_s,
                ld.friction_vel_threshold, lg.vel_threshold, lg.torque_limit) <= 0
                or not 0. < al.kp_scale <= 3.
                or min(lg.friction_coulomb, lg.friction_viscous, lg.force_feedback) < 0
                or max(sh.velocity, al.velocity) > min(leader['velocity_limits'])
                or any(tl.velocity > min(s['velocity_limits']) or
                       tl.acceleration > min(s['acceleration_limits']) for s in (leader, follower))
                or any(v > m for v, m in zip(ld.gravity_torque_limit, leader['max_torque']))):
            raise ValueError('Invalid DAgger motion or torque limit')
