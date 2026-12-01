import json

import pytest
import torch
from safetensors.torch import save_file

from fluxvla.engines.runners.robotwin_eval_runner import _load_state_dict
from fluxvla.engines.utils.sharded_checkpoint import (load_sharded_checkpoint,
                                                      load_single_checkpoint,
                                                      validate_eval_checkpoint)


def write_shards(root):
    weight = torch.arange(6, dtype=torch.float32).reshape(2, 3) / 7
    bias = torch.tensor([0.25, 1.125])
    save_file({'weight': weight}, str(root / 'parameters.safetensors'))
    save_file({
        'bias': bias,
        'teacher': torch.ones(1)
    }, str(root / 'bias.safetensors'))
    mapping = dict(
        weight='parameters.safetensors',
        bias='bias.safetensors',
        teacher='bias.safetensors')
    index = root / 'model.safetensors.index.json'
    index.write_text(json.dumps({'weight_map': mapping}))
    return weight, bias, index, mapping


class MetaLinear(torch.nn.Linear):
    ignored_checkpoint_keys = {'teacher'}

    @staticmethod
    def prepare_checkpoint_tensor(name, tensor):
        return tensor.bfloat16().float() if name == 'weight' else tensor


def test_sharded_and_single_meta_policy_agree(tmp_path):
    weight, bias, _, _ = write_shards(tmp_path)
    model = MetaLinear(3, 2, device='meta')
    validate_eval_checkpoint(tmp_path)
    report = load_sharded_checkpoint(model, tmp_path)
    assert report['bias.safetensors'] == dict(loaded=1, skipped=1)
    torch.testing.assert_close(
        model.weight, weight.bfloat16().float(), atol=0, rtol=0)
    torch.testing.assert_close(model.bias, bias)
    one = MetaLinear(3, 2, device='meta')
    load_single_checkpoint(one, {
        'weight': weight,
        'bias': bias,
        'teacher': torch.ones(1)
    })
    assert torch.equal(one.weight, model.weight)
    assert torch.equal(one.bias, model.bias)


def test_meta_shards_can_load_directly_at_inference_dtype(tmp_path):
    weight, bias, _, _ = write_shards(tmp_path)
    model = MetaLinear(3, 2, device='meta')
    load_sharded_checkpoint(model, tmp_path, device='cpu', dtype=torch.bfloat16)
    torch.testing.assert_close(model.weight, weight.bfloat16())
    torch.testing.assert_close(model.bias, bias.bfloat16())


@pytest.mark.parametrize('issue,exc,match', [
    ('missing_file', FileNotFoundError, 'bias.safetensors'),
    ('missing_key', ValueError, 'missing=.*weight'),
    ('extra_key', ValueError, 'unexpected=.*extra'),
    ('shape', ValueError, 'weight: checkpoint shape'),
    ('wrong_shard', ValueError, 'tensor names differ'),
])
def test_invalid_release_refused(tmp_path, issue, exc, match):
    _, _, index, mapping = write_shards(tmp_path)
    if issue == 'missing_file':
        (tmp_path / 'bias.safetensors').unlink()
    elif issue == 'missing_key':
        del mapping['weight']
    elif issue == 'extra_key':
        mapping['extra'] = 'bias.safetensors'
    elif issue == 'shape':
        save_file({'weight': torch.ones(6)}, str(tmp_path / mapping['weight']))
    else:
        mapping['teacher'] = 'parameters.safetensors'
    index.write_text(json.dumps({'weight_map': mapping}))
    with pytest.raises(exc, match=match):
        load_sharded_checkpoint(MetaLinear(3, 2, device='meta'), tmp_path)


def test_existing_single_file_preserves_parameter_identity_and_dtype(tmp_path):
    path = tmp_path / 'step.pt'
    state = torch.nn.Linear(3, 2).double().state_dict()
    torch.save({'model': state}, path)
    validate_eval_checkpoint(path)
    model = torch.nn.Linear(3, 2)
    original = model.weight
    load_single_checkpoint(model, _load_state_dict(path))
    assert model.weight is original
    assert model.weight.dtype == torch.float32
    torch.testing.assert_close(model.weight, state['weight'].float())
