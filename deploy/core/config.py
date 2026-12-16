"""Typed deployment configuration. Loading only reads YAML files."""
from dataclasses import asdict, dataclass, field, fields, is_dataclass
import math
import os
from pathlib import Path
from string import Template
from typing import get_args, get_origin
from urllib.parse import urlsplit

import yaml

from deploy.cameras import CameraRegistry, StreamConfig
from deploy.policies import PolicyRegistry
from deploy.robots import RobotRegistry
from .types import CAMERA_KEYS, FlatConfigMixin, MITParams, flat_config, to_plain_dict

ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = ROOT / 'deploy/configs'
_LOCAL_DEFAULT = CONFIGS_DIR / 'local/openpi_panthera_15000_async.yaml'
DEFAULT_CONFIG = _LOCAL_DEFAULT if _LOCAL_DEFAULT.exists() else CONFIGS_DIR / 'model/pi05_async.yaml'
_LOCAL_DAGGER = CONFIGS_DIR / 'local/openpi_panthera_15000_dagger.yaml'
DEFAULT_DAGGER_CONFIG = _LOCAL_DAGGER if _LOCAL_DAGGER.exists() else CONFIGS_DIR / 'model/pi05_dagger.yaml'


def _deep_merge(parent, child):
    merged = parent.copy()
    for key, value in child.items():
        if isinstance(value, dict) and isinstance(parent.get(key), dict):
            value = _deep_merge(parent[key], value)
        merged[key] = value
    return merged


def _coerce_children(instance):
    for f in fields(instance):
        if is_dataclass(f.type):
            val = getattr(instance, f.name)
            if isinstance(val, dict):
                setattr(instance, f.name, f.type(**val))


@dataclass
class MotionConfig:
    command_velocity: float = .3
    command_acceleration: float = 1.5
    action_smoothing: str = 'acceleration'
    max_joint_step: float = .04
    max_target_jump: float = 1.75
    max_tracking_error: float = .35


@dataclass
class HomingConfig:
    on_exit: bool = True
    velocity: float = .3
    timeout_s: float = 45
    tolerance: float = .03


@dataclass
class GripperConfig:
    closed: float = 0.
    open: float = 1.6
    open_on_start: bool = True
    max_step: float = .05


@dataclass
class CalibrationConfig:
    joint_signs: list[float] = field(default_factory=lambda: [1.] * 6)
    joint_offsets: list[float] = field(default_factory=lambda: [0.] * 6)


_MIT_DEFAULTS = MITParams()


@dataclass
class MITConfig:
    """YAML-friendly mutable MIT configuration; convert to frozen MITParams for control."""
    kp: list[float] = field(default_factory=lambda: list(_MIT_DEFAULTS.kp))
    kd: list[float] = field(default_factory=lambda: list(_MIT_DEFAULTS.kd))
    gripper_kp: float = _MIT_DEFAULTS.gripper_kp
    gripper_kd: float = _MIT_DEFAULTS.gripper_kd
    gripper_torque: float = _MIT_DEFAULTS.gripper_torque
    gravity_torque_limit: list[float] = field(default_factory=lambda: list(_MIT_DEFAULTS.gravity_torque_limit))
    friction_coulomb: list[float] = field(default_factory=lambda: list(_MIT_DEFAULTS.friction_coulomb))
    friction_viscous: list[float] = field(default_factory=lambda: list(_MIT_DEFAULTS.friction_viscous))
    friction_vel_threshold: float = _MIT_DEFAULTS.friction_vel_threshold

    def to_params(self) -> MITParams:
        return MITParams(**asdict(self))


def _default_streams():
    return {k: StreamConfig(serial=serial, exposure=None, gain=None, white_balance=None,
                            power_line_frequency=None)
            for k, serial in zip(CAMERA_KEYS, ('YOUR_HEAD_CAMERA_SERIAL', 'YOUR_WRIST_CAMERA_SERIAL'))}


@dataclass
class RobotConfig:
    type: str = 'panthera'
    simulated: bool = False
    control_hz: int = 30
    control_mode: str = 'pos_vel'
    servo_hz: int = 180
    feedback_timeout_s: float = .5
    motion: MotionConfig = field(default_factory=MotionConfig)
    homing: HomingConfig = field(default_factory=HomingConfig)
    gripper: GripperConfig = field(default_factory=GripperConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    mit: MITConfig = field(default_factory=MITConfig)
    driver: dict = field(default_factory=dict)

    def __post_init__(self):
        _coerce_children(self)
        if not isinstance(self.driver, dict):
            raise ValueError('Expected robot.driver mapping')


@dataclass
class LeaderGripperConfig:
    shadow_kp: float = .2
    shadow_kd: float = .02
    spring_pos: float = 1.5
    spring_kp: float = 0.
    spring_kd: float = .02
    friction_coulomb: float = .06
    friction_viscous: float = 0.
    vel_threshold: float = .15
    force_feedback: float = 0.
    torque_limit: float = 3.


@dataclass
class LeaderConfig:
    config: str = '${SDK_ROOT}/panthera_python/robot_param/Leader.yaml'
    simulated: bool = False
    active_in_dry_run: bool = True
    motor_timeout_ms: int = 150
    rest_pose: list[float] = field(default_factory=lambda: [0.] * 6)
    gravity_torque_limit: list[float] = field(default_factory=lambda: [15., 30., 30., 15., 5., 5.])
    friction_coulomb: list[float] = field(default_factory=lambda: [.04, .01, .12, .01, .04, .04])
    friction_viscous: list[float] = field(default_factory=lambda: [.01, .01, .05, .01, .02, .02])
    friction_vel_threshold: float = .06
    gripper: LeaderGripperConfig = field(default_factory=LeaderGripperConfig)

    def __post_init__(self):
        _coerce_children(self)


@dataclass
class ShadowConfig:
    enabled: bool = True
    velocity: float = .5
    kp: list[float] = field(default_factory=lambda: [4., 8., 8., 4., 3., .5])
    kd: list[float] = field(default_factory=lambda: [.4, .8, .8, .4, .3, .05])


@dataclass
class AlignConfig:
    velocity: float = .5
    tolerance_rad: float = .05
    timeout_s: float = 5.
    kp_scale: float = 1.5


@dataclass
class TeleopConfig:
    velocity: float = .8
    acceleration: float = 2.
    tracking_error: float = .5
    divergence_limit_rad: float = .3
    divergence_time_s: float = .5


@dataclass
class AutoTakeoverConfig:
    enabled: bool = False
    grab_threshold_rad: float = .15
    grab_time_s: float = .3


@dataclass
class TriggerConfig:
    backend: str = 'keyboard'
    device: str = ''
    mode: str = 'toggle'
    key: str = 'space'


@dataclass
class DaggerConfig:
    enabled: bool = False
    leader: LeaderConfig = field(default_factory=LeaderConfig)
    shadow: ShadowConfig = field(default_factory=ShadowConfig)
    align: AlignConfig = field(default_factory=AlignConfig)
    teleop: TeleopConfig = field(default_factory=TeleopConfig)
    auto_takeover: AutoTakeoverConfig = field(default_factory=AutoTakeoverConfig)
    trigger: TriggerConfig = field(default_factory=TriggerConfig)

    def __post_init__(self):
        _coerce_children(self)


@dataclass
class CameraConfig:
    streams: dict = field(default_factory=_default_streams)
    max_skew_s: float = .08
    max_age_s: float = .25
    simulated: bool = False

    def __post_init__(self):
        if not isinstance(self.streams, dict):
            raise ValueError('Expected cameras.streams mapping')
        self.streams = {
            k: v if isinstance(v, StreamConfig) else StreamConfig(**v)
            for k, v in self.streams.items() if v is not None
        }

    @property
    def camera_keys(self):
        return tuple(self.streams)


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


@flat_config
@dataclass
class PolicyEndpointConfig(FlatConfigMixin):
    endpoint: str = 'tcp://127.0.0.1:5555'
    model: str = ''
    checkpoint: str = ''
    policy_timeout_s: float = 60
    warmup_runs: int = 2
    compress: bool | None = None
    # Serving options also consumed by standalone benchmarks.
    model_config: str = ''
    statistics: str | None = None
    tokenizer_root: str | None = None
    param_dtype: str = 'checkpoint'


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

    @property
    def spec(self):
        return RobotRegistry.get(self.robot.type).spec(self.robot)

    def to_dict(self):
        result = {f.name: to_plain_dict(getattr(self, f.name)) for f in fields(self)}
        _check_resolved(result)
        return result

    @classmethod
    def from_parameters(cls, parameters):
        """Restore a recorded configuration without applying environment overrides."""
        _check_resolved(parameters)
        config = cls(**{f.name: f.type(**parameters.get(f.name, {})) for f in fields(cls)})
        config.validate()
        return config

    @classmethod
    def load(cls, path=DEFAULT_CONFIG, overrides=(), environ=None):
        env = os.environ if environ is None else environ
        groups = {f.name: f.type for f in fields(cls)}
        data, overridden = _read(path, groups, overrides, env)
        variables = {'ROOT': str(ROOT)}
        robot_type = data['robot'].get('type', 'panthera')
        adapter = RobotRegistry.get(robot_type)
        default_driver = getattr(adapter, 'default_driver', None)
        if default_driver is not None:
            data['robot']['driver'] = _deep_merge(default_driver(), data['robot'].get('driver', {}))
        resolve_robot_paths = getattr(adapter, 'resolve_paths', None)
        if resolve_robot_paths is not None:
            resolve_robot_paths(data['robot'], data['dagger'], variables, overridden, _path, root=ROOT)
        data['recorder']['log_root'] = _path(data['recorder']['log_root'], variables)
        _resolve_policy(data['policy'], variables, env, overridden)
        try:
            config = cls(**{k: t(**data[k]) for k, t in groups.items()})
        except TypeError as exc:
            raise ValueError(f'Invalid deployment configuration: {exc}') from exc
        config.validate()
        return config

    @classmethod
    def load_policy(cls, path=DEFAULT_CONFIG, overrides=(), environ=None):
        """Ignore all non-policy sections, including their files and overrides."""
        env = os.environ if environ is None else environ
        data, overridden = _read(path, {'policy': PolicyEndpointConfig}, overrides, env)
        _resolve_policy(data['policy'], {'ROOT': str(ROOT)}, env, overridden)
        try:
            policy = PolicyEndpointConfig(**data['policy'])
        except TypeError as exc:
            raise ValueError(f'Invalid policy configuration: {exc}') from exc
        _validate_policy(policy, None)
        return policy

    def validate(self):
        for section in vars(self).values():
            _validate_types(section)
        r, c, t, rec = self.robot, self.cameras, self.trajectory, self.recorder
        for stream in c.streams.values():
            _validate_types(stream)
        CameraRegistry.validate(c)
        _validate_policy(self.policy, t)
        m, h, g = r.motion, r.homing, r.gripper
        positive = [r.control_hz, r.feedback_timeout_s, h.velocity, h.timeout_s, h.tolerance,
                    m.command_velocity, m.command_acceleration, m.max_joint_step, m.max_target_jump,
                    m.max_tracking_error, g.max_step, rec.recording_queue_size,
                    rec.recording_flush_timeout_s, self.session.max_steps]
        if min(positive) <= 0 or r.feedback_timeout_s > .5 or not 0 <= rec.recording_video_crf <= 51:
            raise ValueError('Invalid timing, safety or recording parameter')
        valid_modes = ('pos_vel', 'mit', 'mit_all') if self.dagger.enabled else ('pos_vel', 'mit_all')
        if r.control_mode not in valid_modes:
            raise ValueError(f'Unknown robot.control_mode: {r.control_mode}')
        if (r.servo_hz <= 0 or ((self.dagger.enabled or r.control_mode == 'mit_all')
                                and (r.servo_hz < r.control_hz or r.servo_hz % r.control_hz))):
            raise ValueError('Invalid robot.servo_hz for control_mode')
        if t.prefill_interval < 1:
            raise ValueError('prefill_interval must be at least 1')
        if (t.inference_mode not in ('sync', 'async') or t.rtc_method not in ('none', 'prefix', 'guidance')
                or t.inference_mode == 'sync' and t.rtc_method != 'none'
                or t.rtc_use_vjp and t.rtc_method != 'guidance'
                or not 0 < t.execute_steps <= t.horizon or not 0 <= t.rtc_delay_steps < t.horizon
                or min(t.rtc_initial_delay_s, t.rtc_margin_steps, t.rtc_decay_steps, t.rtc_guidance_weight) < 0
                or m.action_smoothing not in ('acceleration', 'none')
                or self.session.state_source not in ('measured', 'previous-target')):
            raise ValueError('Invalid trajectory configuration')
        if not self.session.instruction.strip():
            raise ValueError('Instruction is required')
        RobotRegistry.get(r.type).validate(r, self.dagger)


def _validate_policy(p, trajectory):
    _validate_types(p)
    if not p.model or not p.checkpoint or p.warmup_runs < 1 or p.policy_timeout_s <= 0:
        raise ValueError('Invalid policy model, checkpoint or timing')
    endpoint = urlsplit(p.endpoint)
    if not (endpoint.scheme == 'ipc' and endpoint.path or
            endpoint.scheme == 'tcp' and endpoint.hostname and endpoint.port):
        raise ValueError('Expected a TCP or IPC policy endpoint')
    PolicyRegistry.get(p.model).validate(p, trajectory)


def _path(value, variables):
    if not isinstance(value, str):
        raise ValueError(f'Invalid path: {value!r}')
    return str((ROOT / Path(Template(value).substitute(variables)).expanduser()).resolve())


def _resolve_policy(data, variables, env, overridden):
    for key in ('model_config', 'checkpoint', 'statistics', 'tokenizer_root'):
        if data[key]:
            data[key] = _path(data[key], variables)
    adapter = PolicyRegistry.get(data['model'])
    defaults = getattr(adapter, 'default_options', dict)()
    if defaults:
        for k, v in _deep_merge(defaults, data).items():
            data[k] = v
    if hasattr(adapter, 'resolve_options'):
        adapter.resolve_options(data, variables, env, overridden)
    _check_resolved(data)


def _check_resolved(value):
    if isinstance(value, dict):
        if 'base' in value:
            raise ValueError('base is only allowed at the section root')
        if '_options' in value:
            raise ValueError('Reserved key _options is not allowed in configuration')
        for child in value.values():
            _check_resolved(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_resolved(child)


def _merge(group, parent, layer):
    if '_options' in layer:
        raise ValueError(f'Reserved key _options is not allowed in {group}')
    if group == 'cameras' and 'streams' in layer and not isinstance(layer['streams'], dict):
        raise ValueError('Expected cameras.streams mapping')
    if group == 'robot':
        for key in ('motion', 'homing', 'gripper', 'calibration', 'mit', 'driver'):
            if key in layer and not isinstance(layer[key], dict):
                raise ValueError(f'Expected robot.{key} mapping')
    elif group == 'dagger':
        for key in ('leader', 'shadow', 'align', 'teleop', 'auto_takeover', 'trigger'):
            if key in layer and not isinstance(layer[key], dict):
                raise ValueError(f'Expected dagger.{key} mapping')
        if isinstance(layer.get('leader'), dict) and 'gripper' in layer['leader'] and not isinstance(
                layer['leader']['gripper'], dict):
            raise ValueError('Expected dagger.leader.gripper mapping')
    merged = _deep_merge(parent, layer)
    if group == 'cameras' and isinstance(merged.get('streams'), dict):
        merged['streams'] = {k: v for k, v in merged['streams'].items() if v is not None}
    return merged


def _resolve_section(group, raw, path, seen=()):
    if not isinstance(raw, dict):
        raise ValueError(f'Expected {group} mapping in {path}')
    layer = raw.copy()
    base = layer.pop('base', None)
    parent = {}
    if base is not None:
        if not isinstance(base, str) or not base.strip():
            raise ValueError(f'Invalid {group} base path in {path}')
        expanded = Template(base).substitute(ROOT=str(ROOT))
        source = (path.parent / Path(expanded).expanduser()).resolve()
        if source in seen or source == path:
            raise ValueError(f'Cyclic base reference in {group}: {source}')
        parent = _resolve_section(group, yaml.safe_load(source.read_text()), source, (*seen, path))
    return _merge(group, parent, layer)


def _core_defaults(cls):
    instance = cls()
    return {f.name: to_plain_dict(getattr(instance, f.name))
            for f in fields(cls) if f.name != '_options'}


_ENV = {'INFERENCE_MODE': 'trajectory.inference_mode', 'RTC_METHOD': 'trajectory.rtc_method',
        'RTC_DELAY_STEPS': 'trajectory.rtc_delay_steps', 'RTC_USE_VJP': 'trajectory.rtc_use_vjp',
        'POLICY_ENDPOINT': 'policy.endpoint', 'SDK_ROOT': 'robot.driver.sdk_root'}
_STRING_KEYS = frozenset(('serial', 'backend', 'sdk_root', 'robot_config', 'kernel_backend', 'moe_backend'))


def _read(path, groups, overrides, env):
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text())
    policy_only = len(groups) == 1
    if not isinstance(raw, dict) or not policy_only and set(raw) - groups.keys():
        raise ValueError('Unknown deployment section')
    options = {}
    for option in [*(f'{key}={env[name]}' for name, key in _ENV.items() if env.get(name)), *overrides]:
        key, sep, value = option.partition('=')
        group, dot, name = key.partition('.')
        if policy_only and group != 'policy':
            continue
        if not sep or not dot or group not in groups or not name:
            raise ValueError(f'Invalid override: {option}')
        if name == 'base':
            if raw.get(group) is None:
                raw[group] = {}
            elif not isinstance(raw[group], dict):
                raise ValueError(f'Expected {group} mapping in {path}')
            raw[group]['base'] = value
        else:
            options.pop(key, None)
            options[key] = value
    data = {}
    for group, cls in groups.items():
        resolved = _resolve_section(group, raw.get(group, {}), path)
        defaults = _core_defaults(cls)
        if group == 'cameras' and 'streams' in resolved:
            defaults.pop('streams')
        data[group] = _deep_merge(defaults, resolved)
    for key, value in options.items():
        group, *names = key.split('.')
        current = data[group]
        for name in names:
            current = current.get(name) if isinstance(current, dict) else None
        if names[-1] in ('statistics', 'tokenizer_root'):
            parsed = None if value.lower() == 'null' else value
        elif isinstance(current, str) or names[-1] in _STRING_KEYS:
            parsed = value
        else:
            parsed = yaml.safe_load(value)
        if isinstance(current, bool) and type(parsed) is int and parsed in (0, 1):
            parsed = bool(parsed)
        for name in reversed(names):
            parsed = {name: parsed}
        data[group] = _merge(group, data[group], parsed)
    _check_resolved(data)
    return data, set(options)


def _validate_types(section):
    for f in fields(section):
        if f.name == '_options':
            continue
        value = getattr(section, f.name)
        if is_dataclass(f.type):
            if not isinstance(value, f.type):
                raise ValueError(f'Invalid {type(section).__name__}.{f.name}: {value!r}')
            _validate_types(value)
        elif not _matches(value, f.type):
            raise ValueError(f'Invalid {type(section).__name__}.{f.name}: {value!r}')


def _matches(value, typ):
    if typ is float:
        return type(value) in (float, int) and math.isfinite(value)
    if get_origin(typ) is list:
        return isinstance(value, list) and all(_matches(v, get_args(typ)[0]) for v in value)
    if get_args(typ):
        return any(_matches(value, t) for t in get_args(typ))
    return type(value) is typ
