"""Wire-format serializers for ZMQ transport.

Two formats are supported for the predict_action hot path:

- **msgpack** (default): flexible dict-based, zero schema
- **protobuf**: schema-driven, optimal for cross-language clients (C++/Rust)

Format detection: first byte ``0x01`` = protobuf, otherwise msgpack.
"""
from __future__ import annotations
import atexit
from collections import OrderedDict
import inspect
import io
import math
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
import operator
import os
import threading
from typing import Any, Literal
import weakref

import cv2
import msgpack
import numpy as np

FORMAT_MSGPACK: int = 0x00
FORMAT_PROTOBUF: int = 0x01

JPEG_QUALITY = 95
JPEG_KEYS = frozenset({
    'cam_high',
    'cam_left_wrist',
    'cam_right_wrist',
    'agentview_image',
    'robot0_eye_in_hand_image',
})


def detect_format(raw: bytes) -> int:
    if raw and raw[0] == FORMAT_PROTOBUF:
        return FORMAT_PROTOBUF
    return FORMAT_MSGPACK


def encode_raw_ndarray(arr: np.ndarray) -> dict:
    if arr.dtype.hasobject:
        raise ValueError('Object arrays cannot be sent over the wire')
    shape = arr.shape  # ascontiguousarray promotes scalars to one dimension.
    arr = np.ascontiguousarray(arr)
    try:
        data = memoryview(arr).cast('B')
    except (TypeError, ValueError):
        # Empty dimensions and some NumPy dtypes need a flat byte view.
        data = memoryview(arr.reshape(-1).view(np.uint8))
    descriptor = {'__raw_ndarray__': True, 'dtype': arr.dtype.str, 'shape': shape,
                  'data': data}
    if arr.dtype.fields is not None:
        descriptor['descr'] = arr.dtype.descr
    return descriptor


def _record_fields(fields):
    # Msgpack unpacks NumPy's (title, name) tuples as lists, including nested fields.
    return [(tuple(name) if isinstance(name, list) else name,
             _record_fields(fmt) if isinstance(fmt, list) else fmt, *shape)
            for name, fmt, *shape in fields]


def decode_raw_ndarray(obj: dict) -> np.ndarray:
    dtype = (np.lib.format.descr_to_dtype(_record_fields(obj['descr']))
             if 'descr' in obj else np.dtype(obj['dtype']))
    if dtype.hasobject:
        raise ValueError('Object arrays cannot be received over the wire')
    if dtype.itemsize == 0:
        return np.ndarray(obj['shape'], dtype=dtype, buffer=obj['data'])
    return np.frombuffer(obj['data'], dtype=dtype).reshape(obj['shape'])


_SHM_HAS_TRACK = 'track' in inspect.signature(SharedMemory).parameters
_SHM_CACHE_LIMIT = 16
_shm_lock = threading.Lock()
_shm_cache = OrderedDict()


def _open_shm(name):
    if _SHM_HAS_TRACK:
        return SharedMemory(name=name, create=False, track=False)
    shm = SharedMemory(name=name, create=False)
    if os.name == 'posix':
        # The legacy tracker uses a set, not a reference count. A client in
        # this tracking family already owns the registration for its arena.
        tracker_id = os.fstat(resource_tracker.getfd()).st_ino or -os.getpid()
        if not name.startswith(f'p05_{tracker_id:x}_'):
            resource_tracker.unregister(shm._name, 'shared_memory')
    return shm


def _stale_shm(shm, end):
    if shm.buf is None or end > shm.size:
        return True
    if os.name == 'posix':
        stat = os.fstat(shm._fd)
        return stat.st_nlink == 0 or stat.st_size != shm.size
    return False


def decode_shm_ndarray(obj: dict) -> np.ndarray:
    dtype = np.dtype(obj['dtype'])
    if dtype.hasobject:
        raise ValueError('Object arrays cannot be received over the wire')
    shape = tuple(operator.index(dim) for dim in obj['shape'])
    offset, nbytes = operator.index(obj['offset']), operator.index(obj['nbytes'])
    if (offset < 0 or nbytes < 0 or any(dim < 0 for dim in shape)
            or math.prod(shape) * dtype.itemsize != nbytes):
        raise ValueError('Invalid shared memory array shape or byte range')

    name, end = obj['name'], offset + nbytes
    with _shm_lock:
        entry = _shm_cache.get(name)
        if entry is None or _stale_shm(entry[0], end):
            _shm_cache.pop(name, None)
            shm = _open_shm(name)
            if end > shm.size:
                shm.close()
                raise ValueError('Array exceeds shared memory segment')
            # Keep the handle open for all derived arrays, even after eviction.
            # Closing an mmap beneath a live NumPy view can segfault its reader.
            buffer = np.ndarray(shm.size, np.uint8, buffer=shm.buf)
            buffer.setflags(write=False)
            weakref.finalize(buffer, shm.close).atexit = False
            _shm_cache[name] = shm, buffer
            if len(_shm_cache) > _SHM_CACHE_LIMIT:
                _shm_cache.popitem(last=False)
        else:
            _shm_cache.move_to_end(name)
            _, buffer = entry
    arr = np.ndarray(shape, dtype=dtype, buffer=buffer, offset=offset)
    arr.setflags(write=False)
    return arr


def clear_shm_cache():
    """Drop cached mappings. Live array views keep their mapping until released."""
    with _shm_lock:
        _shm_cache.clear()


atexit.register(clear_shm_cache)


def _encode_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def encode_obs_fields(obs: dict, compress: bool = True, *, array_encoder=_encode_npy):
    """Encode observation dict into (images, arrays, strings) dicts.

    Args:
        obs: Raw observation dict.
        compress: JPEG-compress RGB images in JPEG_KEYS.
        array_encoder: Encode other arrays, using .npy bytes for protobuf by default.

    Returns:
        Tuple of (images_bytes_dict, encoded_arrays_dict, strings_dict).
    """
    images, arrays, strings = {}, {}, {}
    for k, v in obs.items():
        if (compress and isinstance(v, np.ndarray) and v.ndim == 3
                and v.dtype == np.uint8 and k in JPEG_KEYS):
            _, jpg = cv2.imencode('.jpg', v,
                                  [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            images[k] = jpg.tobytes()
        elif isinstance(v, np.ndarray):
            arrays[k] = array_encoder(v)
        elif isinstance(v, str):
            strings[k] = v
    return images, arrays, strings


def decode_image(data: bytes) -> np.ndarray:
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def decode_array(data: bytes) -> np.ndarray:
    return np.load(io.BytesIO(data), allow_pickle=False)


class MsgSerializer:
    """Msgpack serializer with built-in numpy array support."""

    @staticmethod
    def to_bytes(data: Any) -> bytes:
        return msgpack.packb(data, default=MsgSerializer._encode, use_bin_type=True)

    @staticmethod
    def from_bytes(data: bytes) -> Any:
        return msgpack.unpackb(data, object_hook=MsgSerializer._decode, raw=False)

    @staticmethod
    def _decode(obj):
        if '__shm_ndarray__' in obj:
            return decode_shm_ndarray(obj)
        if '__raw_ndarray__' in obj:
            return decode_raw_ndarray(obj)
        if '__ndarray__' in obj:
            return decode_array(obj['data'])
        return obj

    @staticmethod
    def _encode(obj):
        if isinstance(obj, np.ndarray):
            return encode_raw_ndarray(obj)
        raise TypeError(f'Cannot serialize {type(obj)}')


class ObsSerializer:
    """Serialize raw observation dicts via msgpack."""

    @staticmethod
    def to_bytes(obs: dict, compress: bool = True) -> bytes:
        images, arrays, strings = encode_obs_fields(obs, compress, array_encoder=encode_raw_ndarray)
        encoded = {k: {'__jpeg__': True, 'data': v} for k, v in images.items()}
        encoded.update(arrays)
        encoded.update(strings)
        return msgpack.packb(encoded, use_bin_type=True)

    @staticmethod
    def from_bytes(data: bytes) -> dict:
        obs = msgpack.unpackb(data, object_hook=MsgSerializer._decode, raw=False)
        for k, v in obs.items():
            if isinstance(v, dict) and '__jpeg__' in v:
                obs[k] = decode_image(v['data'])
            elif isinstance(v, bytes):
                obs[k] = v.decode()
        return obs


class ObsSerializerProto:
    """Serialize raw observation dicts via protobuf Observation message."""

    @staticmethod
    def obs_to_proto(obs: dict, compress: bool = True):
        from .proto import vla_service_pb2 as pb

        images, arrays, strings = encode_obs_fields(obs, compress)
        msg = pb.Observation()
        for k, v in images.items():
            msg.images[k] = v
        for k, v in arrays.items():
            msg.arrays[k] = v
        for k, v in strings.items():
            msg.strings[k] = v
        return msg

    @staticmethod
    def obs_from_proto(msg) -> dict:
        obs: dict = {}
        for k, v in msg.images.items():
            obs[k] = decode_image(v)
        for k, v in msg.arrays.items():
            obs[k] = decode_array(v)
        for k, v in msg.strings.items():
            obs[k] = v
        return obs


def encode_predict_request(
    obs: dict,
    unnorm_key: str,
    fmt: Literal['msgpack', 'protobuf'] = 'msgpack',
    compress: bool = True,
    *, rtc: dict | None = None, seed: int | None = None,
) -> bytes:
    """Encode a predict_action request."""
    if fmt == 'protobuf':
        from .proto import vla_service_pb2 as pb

        req = pb.PredictActionRequest()
        req.obs.CopyFrom(
            ObsSerializerProto.obs_to_proto(obs, compress=compress))
        req.unnorm_key = unnorm_key
        if seed is not None:
            req.seed = seed
        if rtc is not None:
            req.rtc = MsgSerializer.to_bytes(rtc)
        return bytes([FORMAT_PROTOBUF]) + req.SerializeToString()

    payload = ObsSerializer.to_bytes(obs, compress=compress)
    return MsgSerializer.to_bytes({
        'endpoint': 'predict_action',
        'data': {
            'obs_data': payload,
            'unnorm_key': unnorm_key,
            **({'seed': seed} if seed is not None else {}),
            **({'rtc': rtc} if rtc is not None else {}),
        },
    })


def decode_predict_request(raw: bytes, *, include_options=False):
    """Decode a predict_action request.

    Returns:
        (format_tag, obs_dict, unnorm_key)
    """
    fmt = detect_format(raw)
    if fmt == FORMAT_PROTOBUF:
        from .proto import vla_service_pb2 as pb

        req = pb.PredictActionRequest()
        req.ParseFromString(raw[1:])
        obs = ObsSerializerProto.obs_from_proto(req.obs)
        values = (FORMAT_PROTOBUF, obs, req.unnorm_key)
        if include_options:
            return (*values, MsgSerializer.from_bytes(req.rtc) if req.rtc else None,
                    req.seed if req.HasField('seed') else None)
        return values

    parsed = MsgSerializer.from_bytes(raw)
    data = parsed.get('data', {})
    obs = ObsSerializer.from_bytes(data['obs_data'])
    values = (FORMAT_MSGPACK, obs, data.get('unnorm_key', ''))
    return (*values, data.get('rtc'), data.get('seed')) if include_options else values


def encode_predict_response(
    action_data: bytes,
    infer_time: float,
    fmt: int = FORMAT_MSGPACK,
    error: str = '',
    rtc_method: str = 'none',
    rtc_prefix_len: int = 0,
) -> bytes:
    """Encode a predict_action response."""
    if fmt == FORMAT_PROTOBUF:
        from .proto import vla_service_pb2 as pb

        resp = pb.PredictActionResponse()
        if error:
            resp.error = error
        else:
            resp.action_data = action_data
            resp.infer_time = infer_time
            resp.rtc_method = rtc_method
            resp.rtc_prefix_len = rtc_prefix_len
        return bytes([FORMAT_PROTOBUF]) + resp.SerializeToString()

    if error:
        return msgpack.packb({'error': error})
    return msgpack.packb({
        'action_data': action_data,
        'infer_time': infer_time, 'rtc_method': rtc_method, 'rtc_prefix_len': rtc_prefix_len
    })


def decode_predict_response(
    raw: bytes,
    fmt: int = FORMAT_MSGPACK,
) -> dict:
    """Decode a predict_action response."""
    if fmt == FORMAT_PROTOBUF:
        from .proto import vla_service_pb2 as pb

        resp = pb.PredictActionResponse()
        resp.ParseFromString(raw[1:])
        if resp.error:
            return {'error': resp.error}
        return {
            'action_data': resp.action_data,
            'infer_time': resp.infer_time,
            'rtc_method': resp.rtc_method or 'none', 'rtc_prefix_len': resp.rtc_prefix_len,
        }

    return msgpack.unpackb(raw, raw=False)
