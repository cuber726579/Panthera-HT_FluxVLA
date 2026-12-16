"""Parent proxy for the spawned, SDK-owning controller."""
from contextlib import ExitStack
import logging
import multiprocessing as mp
import queue
import sys
import time

from deploy.robots import RobotRegistry
from .controller import open_gripper_timeout
from .ipc import Health, SharedStateBuffer, protected_cleanup
from .loop import run_control


class RobotProcess:
    def __init__(self, config, *, dry_run=False, backend_factory=None, leader_factory=None):
        self.config = config
        ctx = mp.get_context('spawn')
        adapter = RobotRegistry.get(config.robot.type)
        self.shared = SharedStateBuffer(adapter.spec(config.robot), ctx.Lock())
        self.lock, self.memory, self.state = self.shared.lock, self.shared.memory, self.shared.state
        self.pipe, child = ctx.Pipe()
        self.events = ctx.Queue(maxsize=0 if config.dagger.enabled else 1024)
        self.error_pipe, error_writer = ctx.Pipe(duplex=False)
        self.failure = None
        self.sequence = 0
        args = (config, dry_run, adapter, backend_factory, leader_factory, child,
                self.memory.name, self.lock, self.events, error_writer)
        self.process = ctx.Process(target=run_control, args=args, name=f'{config.robot.type}-control')
        self.closed = False
        try:
            self.process.start()
            error_writer.close()
            child.close()
            deadline = time.monotonic() + 20
            while self.snapshot()['health'] == Health.STARTING:
                if time.monotonic() > deadline:
                    raise TimeoutError('Robot startup timed out')
                time.sleep(.005)
        except BaseException:
            error_writer.close()
            child.close()
            self.close()
            raise

    def snapshot(self):
        row = self.shared.read()
        if row['health'] in (Health.STOPPED, Health.FAULT) and row['reason']:
            if self.failure is None:
                try:
                    self.failure = self.error_pipe.recv()
                except (EOFError, OSError):
                    self.failure = RuntimeError(bytes(row['reason']).rstrip(b'\0').decode(errors='replace'))
            raise self.failure
        if row['health'] == Health.FAULT:
            raise RuntimeError(bytes(row['reason']).rstrip(b'\0').decode(errors='replace'))
        if row['health'] == Health.STOPPED and not self.closed:
            raise RuntimeError('Robot process stopped')
        if not self.process.is_alive() and row['health'] != Health.STOPPED:
            raise RuntimeError('Robot process exited unexpectedly')
        return row

    def _command(self, name, *args):
        self.snapshot()
        self.sequence += 1
        try:
            self.pipe.send((name, self.sequence, args))
        except (BrokenPipeError, ConnectionResetError):
            self.snapshot()  # Prefer the controller's fault reason when available.
            raise
        r = self.config.robot
        deadline = time.monotonic() + max(r.homing.timeout_s, open_gripper_timeout(r)) + 5
        while time.monotonic() < deadline:
            if self.pipe.poll(.02):
                try:
                    ident, result = self.pipe.recv()
                except EOFError:
                    self.snapshot()
                    raise RuntimeError('Robot command pipe closed')
                if ident == self.sequence:
                    return result
            self.snapshot()
        raise TimeoutError(f'Robot command timed out: {name}')

    def drain_events(self):
        while True:
            try:
                yield self.events.get_nowait()
            except queue.Empty:
                return

    def begin_episode(self, mode):
        return self._command('begin_episode', mode)

    def set_mode(self, event):
        return self._command('set_mode', event)

    def reserve(self, duration):
        return self._command('reserve', duration)

    def submit(self, reservation, actions, limit=None):
        return self._command('submit', reservation, actions, limit)

    def hold(self):
        """Discard pending motion, brake to rest and reset the episode cursor."""
        with protected_cleanup():
            return self._command('hold')

    def home(self):
        with protected_cleanup():
            self._command('home')

    def open_gripper(self):
        return self._command('open_gripper')

    def close(self, *, return_to_zero=True):
        if self.closed:
            return
        self.closed = True
        # close() is also called from finally/ExitStack and during failed startup.
        # Preserve the active failure and avoid homing with a compromised session.
        original = sys.exc_info()[1]
        normal_close = original is None or isinstance(original, KeyboardInterrupt)
        home_allowed = return_to_zero and normal_close
        try:
            with protected_cleanup():
                self._shutdown(home_allowed, normal_close, check_health=original is None)
        except Exception:
            if original is None:
                raise
            logging.exception('Robot cleanup failed while handling %r', original)

    def _shutdown(self, home_allowed, normal_close, check_health):
        with ExitStack() as resources:
            resources.callback(self.shared.close, unlink=True)
            resources.callback(self.error_pipe.close)
            resources.callback(self.pipe.close)
            resources.callback(self.events.close)
            if self.process.pid and self.process.is_alive():
                try:
                    args = (home_allowed, normal_close)
                    self.pipe.send(('close', 0, args))
                except (BrokenPipeError, OSError):
                    pass
                # A first SIGINT may have interrupted a reserve response larger
                # than the pipe buffer. Drain replies while the child homes.
                deadline = time.monotonic() + self.config.robot.homing.timeout_s + 6
                while self.process.is_alive() and time.monotonic() < deadline:
                    for _ in self.drain_events():
                        pass
                    if self.pipe.poll(.05):
                        try:
                            self.pipe.recv()
                        except EOFError:
                            break
                self.process.join(max(0, deadline - time.monotonic()))
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join()
                    raise TimeoutError('Robot process did not complete shutdown')
            if self.process.pid and check_health:
                self.snapshot()
