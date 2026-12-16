from .base import FollowerBackend, LeaderBackend, RobotAdapter, RobotRegistry
from .panthera.adapter import PantheraAdapter

RobotRegistry.register(PantheraAdapter())
