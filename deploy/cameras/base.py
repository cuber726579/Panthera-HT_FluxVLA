from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from deploy.core.types import CameraFrame, FlatConfigMixin, flat_config


@flat_config
@dataclass
class StreamConfig(FlatConfigMixin):
    backend: str = 'realsense'
    width: int = 640
    height: int = 480
    fps: int = 30
    timeout_ms: int = 1000
    warmup_frames: int = 15


class CameraStream(Protocol):
    def start(self): ...
    def read_frame(self, timeout_ms: int) -> CameraFrame: ...
    def stop(self): ...


class CameraRegistry:
    _streams = {}

    @classmethod
    def register(cls, name, factory):
        cls._streams[name] = factory

    @classmethod
    def get(cls, name):
        if name not in cls._streams:
            raise ValueError(f'Unknown camera backend: {name}')
        return cls._streams[name]

    @classmethod
    def validate(cls, config):
        if not config.streams or min(config.max_skew_s, config.max_age_s) <= 0:
            raise ValueError('Invalid camera configuration')
        devices = set()
        for key, stream in config.streams.items():
            if (not isinstance(key, str) or Path(key).name != key or
                    key in ('', '.', '..', 'qpos', 'task_description', 'rollout', 'observations')):
                raise ValueError(f'Invalid camera key: {key}')
            if (min(stream.width, stream.height, stream.fps, stream.timeout_ms, stream.warmup_frames) <= 0
                    or stream.width % 2 or stream.height % 2):
                raise ValueError(f'Invalid camera geometry or timing: {key}')
            validate = getattr(cls.get(stream.backend), 'validate', None)
            if validate:
                identity = validate(stream)
                if identity is not None:
                    if (stream.backend, identity) in devices:
                        raise ValueError('Distinct camera serial numbers are required')
                    devices.add((stream.backend, identity))
