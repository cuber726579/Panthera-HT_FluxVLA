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
    joint_signs: list[float] = field(default_factory=lambda: [1.] * 6)
    joint_offsets: list[float] = field(default_factory=lambda: [0.] * 6)
    max_torque: list[float] = field(default_factory=lambda: [21., 36., 36., 21., 10., 10.])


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
        for group, key in [('robot', 'sdk_root'), ('robot', 'robot_config'), ('recorder', 'log_root'),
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
        endpoint = urlsplit(p.endpoint)
        if not (endpoint.scheme == 'ipc' and endpoint.path or
                endpoint.scheme == 'tcp' and endpoint.hostname and endpoint.port):
            raise ValueError('Expected a TCP or IPC policy endpoint')
        if (p.model in PI05_MODELS and (p.param_dtype not in ('checkpoint', 'fp32') or p.moe_backend)
                or p.model == 'LingBotVLAV2' and (p.param_dtype not in ('bf16', 'fp32') or p.denoise_steps != 10
                                                   or p.moe_backend not in ('', 'torch', 'triton', 'triton_ordered'))):
            raise ValueError('Invalid precision, denoise steps or MoE backend for the model')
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
