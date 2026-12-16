"""Read resolved rollout metadata and historical flat Panthera logs."""
from dataclasses import dataclass
import json
from pathlib import Path

from deploy.core.types import CAMERA_KEYS, JOINT_NAMES


@dataclass(frozen=True)
class EpisodeMetadata:
    camera_keys: tuple
    joint_names: tuple
    fps: int
    robot_type: str
    arm_dof: int
    gripper_dof: int

    @classmethod
    def parse(cls, data):
        robot = data.get('robot', data)
        cameras = data.get('cameras', {})
        keys = tuple(data.get('camera_keys', cameras.get('camera_keys', cameras.get('streams', CAMERA_KEYS))))
        names = tuple(data.get('joint_names', robot.get('joint_names', JOINT_NAMES)))
        fps = data.get('fps', robot.get('control_hz', 30))
        kind = data.get('robot_type', robot.get('type', 'panthera_follower'))
        signs = robot.get('calibration', robot).get('joint_signs', [])
        n = data.get('arm_dof', robot.get('arm_dof', len(signs) or len(names)-1))
        g = data.get('gripper_dof', robot.get('gripper_dof', len(names)-n))
        if (not keys or len(set(keys)) != len(keys) or not names or n < 1 or g < 0 or n+g != len(names)
                or type(fps) is not int or fps <= 0
                or any(Path(k).name != k or k in ('', '.', '..') for k in keys)):
            raise ValueError('Invalid episode metadata')
        return cls(keys, names, fps, kind, n, g)

    @classmethod
    def load(cls, directory):
        path = directory / 'parameters.json'
        return cls.parse(json.loads(path.read_text()) if path.exists() else {})
