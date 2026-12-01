"""Load an indexed safetensors release into a config-built evaluation model."""
import json
import logging
from pathlib import Path

from safetensors import safe_open


def validate_eval_checkpoint(path):
    if path.is_file() or (path / 'model.safetensors.index.json').is_file():
        return
    raise FileNotFoundError(
        f'Expected a checkpoint file or indexed safetensors directory: {path}')


def _validate_keys(expected, available, ignored):
    missing = expected.keys() - available
    unexpected = available - expected.keys() - ignored
    if missing or unexpected:
        raise ValueError(f'Checkpoint mismatch: missing={sorted(missing)}, '
                         f'unexpected={sorted(unexpected)}')


def _load_tensors(model, expected, keys, get_tensor, *, assign, device=None, dtype=None):
    prepare = getattr(model, 'prepare_checkpoint_tensor', None)
    tensors = {}
    for key in keys:
        tensor = get_tensor(key)
        if tensor.shape != expected[key].shape:
            raise ValueError(f'{key}: checkpoint shape {tensor.shape}, '
                             f'expected {expected[key].shape}')
        tensor = prepare(key, tensor) if prepare else tensor
        if assign and device is not None:
            tensor = tensor.to(device=device, dtype=dtype if tensor.is_floating_point() else None)
        tensors[key] = tensor
    model.load_state_dict(tensors, strict=False, assign=assign)


def load_single_checkpoint(model, state):
    """Load one checkpoint file with support for meta-initialized policies."""
    if not hasattr(model, 'prepare_checkpoint_tensor'):
        model.load_state_dict(state, strict=True)
        return
    expected = model.state_dict()
    ignored = getattr(model, 'ignored_checkpoint_keys', frozenset())
    _validate_keys(expected, state.keys(), ignored)
    _load_tensors(
        model,
        expected,
        expected,
        state.__getitem__,
        assign=any(t.is_meta for t in expected.values()))


def load_sharded_checkpoint(model, directory, *, device=None, dtype=None):
    index = json.loads(
        (directory / 'model.safetensors.index.json').read_text())
    mapping = index['weight_map']
    expected = model.state_dict()
    ignored = getattr(model, 'ignored_checkpoint_keys', frozenset())
    _validate_keys(expected, mapping.keys(), ignored)
    shards = {}
    for key, name in mapping.items():
        if Path(name).name != name:
            raise ValueError(f'Invalid shard filename: {name}')
        shards.setdefault(name, set()).add(key)
    assign = any(t.is_meta for t in expected.values())
    report = {}
    for name, keys in sorted(shards.items()):
        with safe_open(
                str(directory / name), framework='pt', device='cpu') as shard:
            if set(shard.keys()) != keys:
                raise ValueError(
                    f'{name}: tensor names differ from checkpoint index')
            loaded = keys & expected.keys()
            _load_tensors(
                model, expected, loaded, shard.get_tensor, assign=assign,
                device=device, dtype=dtype)
            report[name] = dict(loaded=len(loaded), skipped=len(keys - loaded))
            logging.getLogger(__name__).info(
                '%s: loaded %d tensors, skipped %d training tensors', name,
                len(loaded), len(keys - loaded))
    return report
