"""Check SDK serial selection and ownership without opening any device."""
import glob
from pathlib import Path
import shutil
import subprocess

import yaml


def motor_parameters(path, sdk):
    return yaml.safe_load((Path(path).parent / sdk['param_file']).read_text())['robot']


def serial_ids(motors):
    return {port['serial_id'] for board in motors['CANboard'].values()
            for port in board['CANport'].values()}


def sdk_serial_ports(motor_config):
    """Mirror this SDK's USB VID/PID filter without opening serial devices."""
    valid_vendors = {0xFAE1} if motor_config['board_special_flag'] else {0xCAF1, 0xCAE1}
    ports = []
    for name in sorted(glob.glob(motor_config['Serial_Type'] + '*')):
        sysfs = Path('/sys/class/tty') / Path(name).resolve().name / 'device'
        for parent in sysfs.resolve().parents:
            vendor, product = parent / 'idVendor', parent / 'idProduct'
            if vendor.is_file() and product.is_file():
                if int(vendor.read_text().strip(), 16) in valid_vendors and int(product.read_text().strip(), 16) == 0xFFFF:
                    ports.append(name)
                break
    return ports


def usb_identity(port):
    device = (Path('/sys/class/tty') / Path(port).resolve().name / 'device').resolve()
    for parent in (device, *device.parents):
        if (parent / 'idVendor').is_file():
            def read(name):
                path = parent / name
                return path.read_text().strip() if path.is_file() else ''
            return dict(vid=read('idVendor'), pid=read('idProduct'), serial=read('serial'), path=str(parent))
    return {}


def selected_ports(path, sdk, *, enumerate_ports=None):
    motors = motor_parameters(path, sdk)
    ports = (enumerate_ports or sdk_serial_ports)(motors)
    ids = serial_ids(motors)
    if not ids or min(ids) < 1 or max(ids) > len(ports):
        raise RuntimeError(f'SDK serial IDs {ids} cannot select from {ports}')
    return [ports[i - 1] for i in sorted(ids)]


def check_owners(ports):
    if not shutil.which('fuser'):
        raise RuntimeError('fuser required to check serial ownership')
    owners = subprocess.run(['fuser', *ports], capture_output=True, text=True, timeout=5)
    if owners.returncode != 1 or owners.stdout.strip() or owners.stderr.strip():
        raise RuntimeError(f'SDK serial ports busy or ownership unknown: {owners.stdout} {owners.stderr}')


def preflight(config, sdk, *, enumerate_ports=None):
    enumerate_ports = enumerate_ports or sdk_serial_ports
    robot_cfg = config.driver['robot_config']
    selected_ports(robot_cfg, sdk, enumerate_ports=enumerate_ports)
    check_owners(enumerate_ports(motor_parameters(robot_cfg, sdk)))


def preflight_dual(config, follower, leader, *, enumerate_ports=None, check=None):
    ports = []
    for simulated, path, sdk in (
            (config.robot.simulated, config.robot.driver['robot_config'], follower),
            (config.dagger.leader.simulated, config.dagger.leader.config, leader)):
        if not simulated:
            ports.extend(selected_ports(path, sdk, enumerate_ports=enumerate_ports))
    if len({Path(p).resolve() for p in ports}) != len(ports):
        raise RuntimeError('Leader and follower select the same physical port')
    if ports:
        (check or check_owners)(ports)
