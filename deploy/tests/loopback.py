"""Use ZMQ's in-process transport when the test host forbids binding local sockets."""
from contextlib import ExitStack
import socket
from unittest.mock import patch
from uuid import uuid4

import zmq


def tcp_available():
    try:
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
        return True
    except PermissionError:
        return False


def inproc_transport(remap=False):
    """Share a native context across logical contexts; all sockets still use libzmq."""
    stack = ExitStack()
    native = zmq.Context(io_threads=0)
    stack.callback(native.term)

    class Context:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.term()

        def socket(self, *args, **kwargs):
            return native.socket(*args, **kwargs)

        def term(self):
            pass

    if remap:
        # Preserve separately named frontend and backend endpoints for ROUTER/DEALER tests.
        prefix = uuid4().hex
        bind, connect = zmq.Socket.bind, zmq.Socket.connect

        def local(address):
            return address if address.startswith('inproc://') else 'inproc://' + prefix + address.replace('/', '_')

        stack.enter_context(patch.object(zmq.Socket, 'bind', lambda s, addr: bind(s, local(addr))))
        stack.enter_context(patch.object(zmq.Socket, 'connect', lambda s, addr: connect(s, local(addr))))
    stack.enter_context(patch.object(zmq, 'Context', Context))
    return stack


def server_endpoint(sock, tcp):
    if tcp:
        return f'tcp://127.0.0.1:{sock.bind_to_random_port("tcp://127.0.0.1")}'
    endpoint = 'inproc://' + uuid4().hex
    sock.bind(endpoint)
    return endpoint
