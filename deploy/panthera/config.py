"""Typed deployment configuration. Loading only reads YAML files."""
from dataclasses import asdict, dataclass, field, fields
import math
import os
from pathlib import Path
from string import Template
from typing import get_args, get_origin
from urllib.parse import urlsplit

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'deploy/configs/openpi_panthera_15000_async.yaml'
PI05_MODELS = ('PI05FlowMatching', 'PI05FlowMatchingInference', 'PI05FlowMatchingRTCInference')


@dataclass
class RobotConfig:
    sdk_root: str = '${ROOT}/../Panthera-HT_SDK'
    robot_config: str = '${SDK_ROOT}/panthera_python/robot_param/Follower.yaml'
    simulated: bool = False
    control_hz: int = 30
    control_mode: str = 'pos_vel'
    servo_hz: int = 180
    motor_timeout_ms: int = 500
    feedback_timeout_s: float = .5
    return_to_zero_on_exit: bool = True
    return_zero_velocity: float = .3
    return_zero_timeout_s: float = 45
    return_zero_tolerance: float = .03
    command_velocity: float = .3
    command_acceleration: float = 1.5
    action_smoothing: str = 'acceleration'
    max_joint_step: float = .04
    max_target_jump: float = 1.75
    max_tracking_error: float = .35
    max_gripper_step: float = .05
    gripper_closed: float = 0.
    gripper_open: float = 1.6
    gripper_torque: float = .5
    gripper_velocity: float = .5
    open_gripper_on_start: bool = True
    joint_signs: list[float] = field(default_factory=lambda: [1.] * 6)
    joint_offsets: list[float] = field(default_factory=lambda: [0.] * 6)
    max_torque: list[float] = field(default_factory=lambda: [21., 36., 36., 21., 10., 10.])
    mit_kp: list[float] = field(default_factory=lambda: [10., 21., 21., 16., 13., 2.])
    mit_kd: list[float] = field(default_factory=lambda: [1., 2., 2., .9, .8, .15])
    mit_gripper_kp: float = 4.
    mit_gripper_kd: float = .4
    mit_gripper_torque: float = .5
    mit_gravity_torque_limit: list[float] = field(default_factory=lambda: [15., 30., 30., 15., 5., 5.])
    mit_friction_coulomb: list[float] = field(default_factory=lambda: [.04, .01, .12, .01, .04, .04])
    mit_friction_viscous: list[float] = field(default_factory=lambda: [.01, .01, .05, .01, .02, .02])
    mit_friction_vel_threshold: float = .06


def motor_parameters(path, sdk):
    return yaml.safe_load((Path(path).parent / sdk['param_file']).read_text())['robot']


def serial_ids(motors):
    return {port['serial_id'] for board in motors['CANboard'].values()
            for port in board['CANport'].values()}


@dataclass
class DaggerConfig:
    enabled: bool = False
    leader_config: str = '${SDK_ROOT}/panthera_python/robot_param/Leader.yaml'
    leader_simulated: bool = False
    leader_active_in_dry_run: bool = True
    servo_hz: int = 180
    leader_motor_timeout_ms: int = 150
    leader_rest_pose: list[float] = field(default_factory=lambda: [0.] * 6)
    shadow_track: bool = True
    shadow_velocity: float = .5
    shadow_kp: list[float] = field(default_factory=lambda: [4, 8, 8, 4, 3, .5])
    shadow_kd: list[float] = field(default_factory=lambda: [.4, .8, .8, .4, .3, .05])
    align_velocity: float = .5
    align_tolerance_rad: float = .05
    align_timeout_s: float = 5.
    align_kp_scale: float = 1.5
    teleop_velocity: float = .8
    teleop_acceleration: float = 2.
    teleop_tracking_error: float = .5
    divergence_limit_rad: float = .3
    divergence_time_s: float = .5
    gravity_torque_limit: list[float] = field(default_factory=lambda: [15, 30, 30, 15, 5, 5])
    follower_teleop_mode: str = 'pos_vel'
    follower_teleop_kp: list[float] = field(default_factory=lambda: [10., 21., 21., 16., 13., 1.])
    follower_teleop_kd: list[float] = field(default_factory=lambda: [1., 2., 2., .9, .8, .1])
    follower_teleop_gripper_kp: float = 4.
    follower_teleop_gripper_kd: float = .4
    follower_teleop_gripper_torque: float = .5
    follower_gravity_torque_limit: list[float] = field(default_factory=lambda: [15., 30., 30., 15., 5., 5.])
    friction_coulomb: list[float] = field(default_factory=lambda: [.15, .01, .12, .01, .04, .04])
    friction_viscous: list[float] = field(default_factory=lambda: [.05, .01, .05, .01, .02, .02])
    friction_vel_threshold: float = .02
    gripper_shadow_kp: float = .2
    gripper_shadow_kd: float = .02
    gripper_spring_pos: float = 1.5
    gripper_spring_kp: float = 0.
    gripper_spring_kd: float = .02
    leader_gripper_friction_coulomb: float = .06
    leader_gripper_friction_viscous: float = 0.
    leader_gripper_vel_threshold: float = .15
    leader_gripper_force_feedback: float = 0.
    leader_gripper_torque_limit: float = 3.
    auto_takeover: bool = False
    grab_threshold_rad: float = .15
    grab_time_s: float = .3
    trigger_backend: str = 'keyboard'
    trigger_device: str = ''
    trigger_mode: str = 'toggle'
    trigger_key: str = 'space'

    def validate(self, robot, follower):
        from .leader import JointLimits
        leader = yaml.safe_load(Path(self.leader_config).read_text())['robot']
        limits = JointLimits.intersection(follower, leader)
        ids = [serial_ids(motor_parameters(path, sdk)) for path, sdk in
               [(self.leader_config, leader), (robot.robot_config, follower)]]
        if any(len(x) != 1 or min(x) < 1 for x in ids) or ids[0] == ids[1]:
            raise ValueError('Expected distinct leader and follower serial_id')
        if (len(self.leader_rest_pose) != 6 or
                not all(lo <= min(0, q) and max(0, q) <= hi for lo, hi, q in
                        zip(limits.lower, limits.upper, self.leader_rest_pose))):
            raise ValueError('Zero and leader_rest_pose must lie inside joint intersection')
        if (robot.control_hz != 30 or self.servo_hz <= 0 or self.servo_hz % robot.control_hz
                or not 0 < self.leader_motor_timeout_ms <= 500):
            raise ValueError('Invalid servo_hz, control_hz or leader_motor_timeout_ms')
        if (self.trigger_backend not in ('keyboard', 'evdev', 'none')
                or self.trigger_mode not in ('toggle', 'hold') or not self.trigger_key.strip()
                or self.trigger_backend == 'evdev' and not self.trigger_device.strip()):
            raise ValueError('Invalid trigger configuration')
        if self.follower_teleop_mode not in ('pos_vel', 'mit', 'mit_all'):
            raise ValueError(f'Unknown follower_teleop_mode: {self.follower_teleop_mode}')
        for gains in (self.shadow_kp, self.shadow_kd, self.friction_coulomb, self.friction_viscous,
                      self.gravity_torque_limit, self.follower_teleop_kp, self.follower_teleop_kd,
                      self.follower_gravity_torque_limit):
            if len(gains) != 6 or min(gains) < 0:
                raise ValueError('Expected six nonnegative gains')
        for key in ('velocity_limits', 'acceleration_limits', 'max_torque'):
            if len(leader[key]) != 6 or not all(_matches(v, float) and v > 0 for v in leader[key]):
                raise ValueError(f'Invalid leader SDK {key}')
        if (not _has_gripper(leader, Path(self.leader_config)) or not leader['gripper_limits']['lower'] <=
                self.gripper_spring_pos <= leader['gripper_limits']['upper']
                or min(self.gripper_shadow_kp, self.gripper_shadow_kd,
                       self.gripper_spring_kp, self.gripper_spring_kd) < 0):
            raise ValueError('Invalid leader gripper configuration')
        if not (limits.lower[6] <= min(robot.gripper_closed, robot.gripper_open)
                and max(robot.gripper_closed, robot.gripper_open) <= limits.upper[6]):
            raise ValueError('Gripper calibration outside dual arm intersection')
        if self.trigger_backend == 'keyboard' and self.trigger_mode == 'hold':
            raise ValueError('Hold requires evdev key-release events; use keyboard with toggle')
        if (min(self.shadow_velocity, self.align_velocity, self.align_tolerance_rad, self.align_timeout_s,
                self.teleop_velocity, self.teleop_acceleration, self.teleop_tracking_error, self.divergence_limit_rad,
                self.divergence_time_s, self.grab_threshold_rad, self.grab_time_s, self.friction_vel_threshold,
                self.leader_gripper_vel_threshold, self.leader_gripper_torque_limit,
                self.follower_teleop_gripper_torque) <= 0
                or not 0. < self.align_kp_scale <= 3.
                or min(self.follower_teleop_gripper_kp, self.follower_teleop_gripper_kd,
                       self.leader_gripper_friction_coulomb, self.leader_gripper_friction_viscous,
                       self.leader_gripper_force_feedback) < 0
                or max(self.shadow_velocity, self.align_velocity) > min(leader['velocity_limits'])
                or any(self.teleop_velocity > min(s['velocity_limits']) or
                       self.teleop_acceleration > min(s['acceleration_limits']) for s in (leader, follower))
                or any(v > m for v, m in zip(self.gravity_torque_limit, leader['max_torque']))
                or any(v > m for v, m in zip(self.follower_gravity_torque_limit, follower['max_torque']))):
            raise ValueError('Invalid DAgger motion or torque limit')


@dataclass
class CameraConfig:
    head_serial: str = '153122074552'
    wrist_serial: str = '260522273111'
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    camera_timeout_ms: int = 1000
    camera_warmup_frames: int = 15
    max_skew_s: float = .08
    max_age_s: float = .25
    head_exposure: int | None = None
    head_gain: int | None = None
    head_white_balance: int | None = None
    head_hue: int | None = None
    wrist_exposure: int | None = None
    wrist_gain: int | None = None
    wrist_white_balance: int | None = None
    wrist_hue: int | None = None
    power_line_frequency: int | None = None
    simulated: bool = False


@dataclass
class TrajectoryConfig:
    inference_mode: str = 'sync'
    execute_steps: int = 15
    horizon: int = 50
    rtc_method: str = 'none'
    rtc_delay_steps: int = 0
    rtc_initial_delay_s: float = .3
    rtc_margin_steps: int = 2
    rtc_decay_steps: int = 8
    rtc_guidance_weight: float = 5
    rtc_use_vjp: bool = False
    prefill_interval: int = 1


@dataclass
class PolicyEndpointConfig:
    endpoint: str = 'tcp://127.0.0.1:5555'
    model: str = ''
    checkpoint: str = ''
    policy_timeout_s: float = 60
    warmup_runs: int = 2
    compress: bool | None = None
    # Used by deploy.panthera.serve on the server host.
    model_config: str = ''
    statistics: str | None = None
    tokenizer_root: str | None = None
    param_dtype: str = 'checkpoint'
    moe_backend: str = ''
    denoise_steps: int = 10
    kernel_backend: str = ''

    def validate_precision(self):
        if (self.model in PI05_MODELS and (self.param_dtype not in ('checkpoint', 'fp32') or self.moe_backend)
                or self.model == 'LingBotVLAV2' and (self.param_dtype not in ('bf16', 'fp32') or self.denoise_steps != 10
                                                   or self.moe_backend not in ('', 'torch', 'triton', 'triton_ordered'))):
            raise ValueError('Invalid precision, denoise steps or MoE backend for the model')

    def validate_kernel_backend(self):
        if self.kernel_backend and (
                self.model != 'PI05FlowMatchingRTCInference' or
                self.kernel_backend not in ('cublas', 'triton_legacy', 'fp8', 'fp8_prefill', 'mxfp8', 'nvfp4')):
            raise ValueError(f'Invalid kernel_backend {self.kernel_backend!r} for {self.model}')


@dataclass
class RecorderConfig:
    log_root: str = '${ROOT}/deploy/runs'
    save_observations: bool = True
    recording_queue_size: int = 128
    recording_video_crf: int = 23
    recording_flush_timeout_s: float = 30


@dataclass
class SessionConfig:
    instruction: str = 'pick up the pill bottle'
    state_source: str = 'previous-target'
    seed: int = 7
    max_steps: int = 600


@dataclass
class DeployConfig:
    robot: RobotConfig
    cameras: CameraConfig
    trajectory: TrajectoryConfig
    policy: PolicyEndpointConfig
    recorder: RecorderConfig
    session: SessionConfig
    dagger: DaggerConfig = field(default_factory=DaggerConfig)

    @classmethod
    def load(cls, path=DEFAULT_CONFIG, overrides=(), environ=None):
        cfg = cls._read(path, overrides, environ)
        cfg.validate()
        return cfg

    @classmethod
    def load_policy(cls, path=DEFAULT_CONFIG, overrides=(), environ=None):
        """Read model-host settings without requiring a locally installed robot SDK."""
        policy = cls._read(path, overrides, environ).policy
        _validate_types(policy)
        policy.validate_kernel_backend()
        policy.validate_precision()
        return policy

    @classmethod
    def _read(cls, path, overrides, environ):
        env = os.environ if environ is None else environ
        raw = yaml.safe_load(Path(path).read_text())
        groups = {f.name: f.type for f in fields(cls)}
        if not isinstance(raw, dict) or set(raw) - groups.keys():
            raise ValueError('Unknown deployment section')
        data = {k: {**asdict(t()), **raw.get(k, {})} for k, t in groups.items()}
        env_keys = {'INFERENCE_MODE': 'trajectory.inference_mode', 'RTC_METHOD': 'trajectory.rtc_method',
                    'RTC_DELAY_STEPS': 'trajectory.rtc_delay_steps', 'RTC_USE_VJP': 'trajectory.rtc_use_vjp',
                    'POLICY_ENDPOINT': 'policy.endpoint', 'SDK_ROOT': 'robot.sdk_root'}
        sdk_root_overridden = False
        for option in [*(f'{key}={env[name]}' for name, key in env_keys.items() if env.get(name)), *overrides]:
            key, sep, value = option.partition('=')
            group, _, name = key.partition('.')
            if not sep or group not in data or name not in data[group]:
                raise ValueError(f'Invalid override: {option}')
            typ = next(f.type for f in fields(groups[group]) if f.name == name)
            if typ is str or (typ == (str | None) and value.lower() != 'null'):
                parsed = value
            else:
                parsed = yaml.safe_load(value)
            if typ is bool and type(parsed) is int and parsed in (0, 1):
                parsed = bool(parsed)
            data[group][name] = parsed
            if key == 'robot.sdk_root':
                sdk_root_overridden = True

        variables = {'ROOT': str(ROOT)}
        for group, key in [('robot', 'sdk_root'), ('robot', 'robot_config'), ('dagger', 'leader_config'), ('recorder', 'log_root'),
                           *(('policy', k) for k in ('model_config', 'checkpoint', 'statistics', 'tokenizer_root'))]:
            value = data[group][key]
            if value:
                path = (ROOT / Path(Template(value).substitute(variables)).expanduser()).resolve()
                if key == 'sdk_root':
                    sibling_sdk = ROOT.parent / 'Panthera-HT_SDK'
                    if not sdk_root_overridden and not path.exists() and sibling_sdk.exists():
                        path = sibling_sdk.resolve()
                    variables['SDK_ROOT'] = str(path)
                data[group][key] = str(path)
        return cls(**{k: t(**data[k]) for k, t in groups.items()})

    def validate(self):
        for section in vars(self).values():
            _validate_types(section)
        r, c, t, p, rec = self.robot, self.cameras, self.trajectory, self.policy, self.recorder
        p.validate_kernel_backend()
        sdk = yaml.safe_load(Path(r.robot_config).read_text())['robot']
        if not _has_gripper(sdk, Path(r.robot_config)):
            raise ValueError('Panthera policy requires a gripper')
        for key in ['max_torque', 'velocity_limits', 'acceleration_limits']:
            if len(sdk[key]) != 6 or not all(_matches(x, float) and x > 0 for x in sdk[key]):
                raise ValueError(f'Invalid SDK {key}')
        limits = sdk['joint_limits']
        if (any(len(limits[k]) != 6 for k in ('lower', 'upper')) or
                not all(math.isfinite(lo) and math.isfinite(hi) and lo <= 0 <= hi and lo < hi
                        for lo, hi in zip(limits['lower'], limits['upper']))):
            raise ValueError('Zero must be reachable within SDK joint limits')
        if (len(r.max_torque) != 6 or any(not 0 < v <= m for v, m in zip(r.max_torque, sdk['max_torque']))
                or r.command_velocity > min(sdk['velocity_limits'])
                or r.command_acceleration > min(sdk['acceleration_limits'])):
            raise ValueError('Command exceeds SDK torque, velocity or acceleration limit')
        lo, hi = (sdk['gripper_limits'][k] for k in ('lower', 'upper'))
        if not (lo <= r.gripper_closed <= hi and lo <= r.gripper_open <= hi and r.gripper_closed != r.gripper_open):
            raise ValueError('Invalid gripper calibration')
        if len(r.joint_signs) != 6 or set(r.joint_signs) - {-1, 1} or len(r.joint_offsets) != 6:
            raise ValueError('Invalid joint calibration')
        if not c.head_serial or not c.wrist_serial or c.head_serial == c.wrist_serial:
            raise ValueError('Two distinct camera serial numbers are required')
        if any(v is not None and v <= 0 for v in (c.head_exposure, c.wrist_exposure,
                                                  c.head_white_balance, c.wrist_white_balance)):
            raise ValueError('Manual camera exposure and white balance must be positive')
        if any(v is not None and v < 0 for v in (c.head_gain, c.wrist_gain)):
            raise ValueError('Manual camera gain must be nonnegative')
        if any(v is not None and not -180 <= v <= 180 for v in (c.head_hue, c.wrist_hue)):
            raise ValueError('Camera hue must be between -180 and 180')
        if c.power_line_frequency is not None and c.power_line_frequency not in (0, 1, 2, 3):
            raise ValueError('Invalid cameras.power_line_frequency (expected 0, 1, 2 or 3)')
        positive = [r.control_hz, r.motor_timeout_ms, r.feedback_timeout_s, r.return_zero_velocity,
                    r.return_zero_timeout_s, r.return_zero_tolerance, r.command_velocity, r.command_acceleration,
                    r.max_joint_step, r.max_target_jump, r.max_tracking_error, r.max_gripper_step,
                    r.gripper_torque, r.gripper_velocity, c.camera_width, c.camera_height, c.camera_fps,
                    c.camera_timeout_ms, c.camera_warmup_frames, c.max_skew_s, c.max_age_s, p.policy_timeout_s,
                    p.denoise_steps, rec.recording_queue_size, rec.recording_flush_timeout_s, self.session.max_steps]
        if (min(positive) <= 0 or not 2000/r.control_hz < r.motor_timeout_ms <= 32760
                or r.feedback_timeout_s > .5 or c.camera_width % 2 or c.camera_height % 2
                or p.warmup_runs < 1 or not 0 <= rec.recording_video_crf <= 51):
            raise ValueError('Invalid timing, safety or recording parameter')
        if r.control_mode not in ('pos_vel', 'mit_all'):
            raise ValueError(f'Unknown robot.control_mode: {r.control_mode}')
        if r.servo_hz <= 0 or (r.control_mode == 'mit_all' and (r.servo_hz < r.control_hz or r.servo_hz % r.control_hz)):
            raise ValueError('Invalid robot.servo_hz for control_mode')
        for gains in (r.mit_kp, r.mit_kd, r.mit_gravity_torque_limit,
                      r.mit_friction_coulomb, r.mit_friction_viscous):
            if len(gains) != 6 or min(gains) < 0:
                raise ValueError('Expected six nonnegative MIT gains')
        if (min(r.mit_gripper_torque, r.mit_friction_vel_threshold) <= 0
                or min(r.mit_gripper_kp, r.mit_gripper_kd) < 0
                or any(v > m for v, m in zip(r.mit_gravity_torque_limit, sdk['max_torque']))):
            raise ValueError('Invalid robot MIT gripper, friction or gravity torque parameter')
        if p.model == 'PI05FlowMatchingRTCInference' and t.rtc_method == 'guidance':
            raise ValueError('PI05FlowMatchingRTCInference only supports none or prefix RTC')
        if t.prefill_interval < 1:
            raise ValueError('prefill_interval must be at least 1')
        if t.prefill_interval > 1 and (p.model != 'PI05FlowMatchingRTCInference' or t.inference_mode != 'async'):
            raise ValueError('prefill_interval > 1 requires async PI05FlowMatchingRTCInference')
        if p.model == 'PI05FlowMatchingInference' and t.rtc_method != 'none':
            raise ValueError('PI05FlowMatchingInference does not support RTC conditioning')
        if (t.inference_mode not in ('sync', 'async') or t.rtc_method not in ('none', 'prefix', 'guidance')
                or t.inference_mode == 'sync' and t.rtc_method != 'none'
                or t.rtc_use_vjp and t.rtc_method != 'guidance'
                or not 0 < t.execute_steps <= t.horizon or not 0 <= t.rtc_delay_steps < t.horizon
                or min(t.rtc_initial_delay_s, t.rtc_margin_steps, t.rtc_decay_steps, t.rtc_guidance_weight) < 0
                or r.action_smoothing not in ('acceleration', 'none')
                or self.session.state_source not in ('measured', 'previous-target')):
            raise ValueError('Invalid trajectory configuration')
        if self.dagger.enabled:
            self.dagger.validate(r, sdk)
        endpoint = urlsplit(p.endpoint)
        if not (endpoint.scheme == 'ipc' and endpoint.path or
                endpoint.scheme == 'tcp' and endpoint.hostname and endpoint.port):
            raise ValueError('Expected a TCP or IPC policy endpoint')
        p.validate_precision()
        if not (p.model and p.checkpoint and self.session.instruction.strip()):
            raise ValueError('Model, checkpoint and instruction are required')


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


def _validate_types(section):
    for f in fields(section):
        value = getattr(section, f.name)
        if not _matches(value, f.type):
            raise ValueError(f'Invalid {type(section).__name__}.{f.name}: {value!r}')


def _matches(value, typ):
    if typ is float:
        return type(value) in (float, int) and math.isfinite(value)
    if get_origin(typ) is list:
        return isinstance(value, list) and all(_matches(v, get_args(typ)[0]) for v in value)
    if get_args(typ):
        return any(_matches(value, t) for t in get_args(typ))
    return type(value) is typ
