from .base import CameraRegistry, CameraStream, StreamConfig
from .realsense import RealSenseStream
from .simulated import SimulatedStream

CameraRegistry.register('realsense', RealSenseStream)
CameraRegistry.register('simulated', SimulatedStream)

from .manager import CameraHub
