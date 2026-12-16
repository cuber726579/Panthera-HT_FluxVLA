from .base import ModelOptions

PI05_MODELS = ('PI05FlowMatching', 'PI05FlowMatchingInference', 'PI05FlowMatchingRTCInference')
PI05_OPTIONS = ('denoise_steps', 'kernel_backend')


class PI05Adapter(ModelOptions):
    model_names = PI05_MODELS

    def default_options(self):
        return {'denoise_steps': 10, 'kernel_backend': ''}

    def validate(self, p, trajectory=None):
        unknown = set(p.plugin_options()) - set(PI05_OPTIONS)
        if unknown:
            raise ValueError(f'Unknown policy options for {p.model}: {sorted(unknown)}')
        kernel = p.model == 'PI05FlowMatchingRTCInference'
        if not isinstance(p.kernel_backend, str) or (
                p.kernel_backend and (not kernel or p.kernel_backend not in (
                    'cublas', 'triton_legacy', 'fp8', 'fp8_prefill', 'mxfp8', 'nvfp4'))):
            raise ValueError(f'Invalid kernel_backend {p.kernel_backend!r} for {p.model}')
        if p.param_dtype not in ('checkpoint', 'fp32') or type(p.denoise_steps) is not int or p.denoise_steps < 1:
            raise ValueError('Invalid precision or denoise steps for the model')
        if trajectory is None:
            return
        if kernel and trajectory.rtc_method == 'guidance':
            raise ValueError('PI05FlowMatchingRTCInference only supports none or prefix RTC')
        if trajectory.prefill_interval > 1 and (not kernel or trajectory.inference_mode != 'async'):
            raise ValueError('prefill_interval > 1 requires async PI05FlowMatchingRTCInference')
        if p.model == 'PI05FlowMatchingInference' and trajectory.rtc_method != 'none':
            raise ValueError('PI05FlowMatchingInference does not support RTC conditioning')

    def serve_overrides(self, policy):
        options, env = super().serve_overrides(policy)
        if policy.statistics:
            env['PANTHERA_NORM_STATS'] = policy.statistics
        if policy.kernel_backend:
            options['inference_model.kernel_backend'] = policy.kernel_backend
        if policy.param_dtype == 'fp32':
            options['inference.param_dtype'] = 'fp32'
            options['inference.enable_model_dtype_cast'] = True
        if policy.tokenizer_root:
            env['QWEN3VL_PATH'] = policy.tokenizer_root
            options['inference.dataset.model_path'] = policy.tokenizer_root
            options['inference.dataset.transforms.2.model_path'] = policy.tokenizer_root
        options['inference_model.num_steps'] = policy.denoise_steps
        return options, env
