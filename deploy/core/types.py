"""Shared data contracts. Joint vectors put the arm before any grippers."""
from copy import deepcopy
from dataclasses import dataclass, field, fields, is_dataclass
from enum import IntEnum
from functools import wraps
from typing import TypedDict

import numpy as np

CAMERA_KEYS = ('cam_high', 'cam_left_wrist')
JOINT_NAMES = tuple(f'joint{i}.pos' for i in range(1, 7)) + ('gripper.pos',)
COMMAND = 'command'
PREDICTION = 'prediction'
INFERENCE_REQUEST = 'inference_request'


@dataclass(frozen=True)
class RobotSpec:
    robot_type: str = 'panthera'
    arm_dof: int = 6
    gripper_dof: int = 1
    joint_names: tuple[str, ...] = ()

    def __post_init__(self):
        if self.arm_dof < 1 or self.gripper_dof < 0:
            raise ValueError('Invalid robot dimensions')
        names = self.joint_names or (
            tuple(f'joint{i+1}.pos' for i in range(self.arm_dof)) +
            tuple('gripper.pos' if self.gripper_dof == 1 else f'gripper{i+1}.pos'
                  for i in range(self.gripper_dof)))
        if len(names) != self.total_dof or len(set(names)) != len(names):
            raise ValueError('Expected one unique name per joint')
        object.__setattr__(self, 'joint_names', tuple(names))

    @property
    def total_dof(self):
        return self.arm_dof + self.gripper_dof


@dataclass(frozen=True)
class JointLimits:
    lower: np.ndarray
    upper: np.ndarray

    def __post_init__(self):
        lo, hi = np.asarray(self.lower, float), np.asarray(self.upper, float)
        if (lo.ndim != 1 or not lo.size or lo.shape != hi.shape or
                not np.all(np.isfinite(lo) & np.isfinite(hi) & (lo < hi))):
            raise ValueError('Empty or invalid joint limit intersection')
        object.__setattr__(self, 'lower', lo)
        object.__setattr__(self, 'upper', hi)

    @classmethod
    def intersection(cls, *limits):
        def bounds(arm, side):
            if isinstance(arm, cls):
                return getattr(arm, side)
            return np.r_[arm['joint_limits'][side], arm['gripper_limits'][side]]
        return cls(np.maximum.reduce([bounds(a, 'lower') for a in limits]),
                   np.minimum.reduce([bounds(a, 'upper') for a in limits]))


@dataclass(frozen=True)
class MITParams:
    kp: tuple[float, ...] = (10., 21., 21., 16., 13., 2.)
    kd: tuple[float, ...] = (1., 2., 2., .9, .8, .15)
    gripper_kp: float = 4.
    gripper_kd: float = .4
    gripper_torque: float = .5
    gravity_torque_limit: tuple[float, ...] = (15., 30., 30., 15., 5., 5.)
    friction_coulomb: tuple[float, ...] = (.04, .01, .12, .01, .04, .04)
    friction_viscous: tuple[float, ...] = (.01, .01, .05, .01, .02, .02)
    friction_vel_threshold: float = .06

    def __post_init__(self):
        for name in ('kp', 'kd', 'gravity_torque_limit', 'friction_coulomb', 'friction_viscous'):
            object.__setattr__(self, name, tuple(getattr(self, name)))


@dataclass(frozen=True)
class ArmState:
    q: np.ndarray
    v: np.ndarray
    tau: np.ndarray


@dataclass(frozen=True)
class CameraFrame:
    key: str
    rgb: np.ndarray
    meta: dict

    def __post_init__(self):
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or self.rgb.dtype != np.uint8:
            raise ValueError('Expected an RGB uint8 frame')
        self.rgb.flags.writeable = False


class ControlHealth(IntEnum):
    STARTING = 0
    READY = 1
    BRAKING = 2
    HOMING = 3
    STOPPED = 4
    FAULT = 5


class ControlSnapshot(TypedDict):
    measured: np.ndarray
    last_target: np.ndarray
    velocity: np.ndarray
    cursor: int
    tick_ns: int
    remaining: int
    resync: bool
    health: ControlHealth
    reason: bytes
    control_mode: str
    leader_measured: np.ndarray
    leader_target: np.ndarray
    segment_id: int
    hold_reason: str
    step: int


def to_plain_dict(obj):
    if hasattr(obj, 'to_dict') and callable(obj.to_dict):
        return obj.to_dict()
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_plain_dict(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, dict):
        return {k: to_plain_dict(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_plain_dict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_plain_dict(v) for v in obj)
    return obj


@dataclass
class FlatConfigMixin:
    """Dataclass base supporting flat adapter-specific fields without an extra wrapper."""
    _options: dict = field(default_factory=dict, repr=False, kw_only=True)

    def plugin_options(self) -> dict:
        return self._options

    def to_dict(self) -> dict:
        out = {f.name: to_plain_dict(getattr(self, f.name))
               for f in fields(self) if f.name != '_options'}
        for k, v in self._options.items():
            out[k] = to_plain_dict(v)
        return out

    def __getattr__(self, name: str):
        if name.startswith('_'):
            raise AttributeError(name)
        opts = self.__dict__.get('_options')
        if opts is not None and name in opts:
            return opts[name]
        raise AttributeError(name)

    def __setattr__(self, name: str, value):
        if name == '_options' or name in self.__dataclass_fields__ or name.startswith('_'):
            object.__setattr__(self, name, value)
            return
        self._options[name] = value

    def __repr__(self) -> str:
        parts = [f'{f.name}={getattr(self, f.name)!r}' for f in fields(self) if f.name != '_options']
        parts.extend(f'{k}={v!r}' for k, v in self._options.items())
        return f'{type(self).__name__}({", ".join(parts)})'


def flat_config(cls):
    """Wrap dataclass __init__ so unknown kwargs are stored flatly in _options."""
    orig_init = cls.__init__
    core = {f.name for f in fields(cls) if f.name != '_options'}

    @wraps(orig_init)
    def construct(self, *args, **kwargs):
        base_opts = kwargs.pop('_options', None)
        core_kwargs = {}
        extra_kwargs = {}
        for k, v in kwargs.items():
            if k in core:
                core_kwargs[k] = v
            else:
                extra_kwargs[k] = v
        merged = deepcopy(base_opts) if base_opts else {}
        merged.update(extra_kwargs)
        orig_init(self, *args, _options=merged, **core_kwargs)

    cls.__init__ = construct
    return cls
