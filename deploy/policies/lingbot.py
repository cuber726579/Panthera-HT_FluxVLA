from .base import ModelOptions

LINGBOT_OPTIONS = ('moe_backend',)


class LingBotAdapter(ModelOptions):
    model_names = ('LingBotVLAV2',)

    def default_options(self):
        return {'moe_backend': ''}

    def validate(self, p, trajectory=None):
        unknown = set(p.plugin_options()) - set(LINGBOT_OPTIONS)
        if unknown:
            raise ValueError(f'Unknown policy options for {p.model}: {sorted(unknown)}')
        if (p.param_dtype not in ('bf16', 'fp32')
                or not isinstance(p.moe_backend, str)
                or p.moe_backend not in ('', 'torch', 'triton', 'triton_ordered')):
            raise ValueError('Invalid precision or MoE backend for the model')
        if trajectory and trajectory.prefill_interval > 1:
            raise ValueError('LingBot does not support prefill_interval > 1')

    def serve_overrides(self, policy):
        options, env = super().serve_overrides(policy)
        if policy.statistics:
            env['PANTHERA_NORM_STATS'] = policy.statistics
        if policy.tokenizer_root:
            env['QWEN3VL_PATH'] = policy.tokenizer_root
        if policy.moe_backend:
            options['inference_model.moe_backend'] = policy.moe_backend
        return options, env
