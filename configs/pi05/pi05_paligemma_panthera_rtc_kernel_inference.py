_base_ = ['./pi05_paligemma_panthera_inference.py']

# The Panthera base supplies the checkpoint's SigLIP and Gemma dimensions.
inference_model = dict(
    type='PI05FlowMatchingRTCInference',
    num_views=2,
    triton_max_prompt_len=64,
    num_steps=10,
    ori_action_dim=7,
    max_action_dim=32,
    n_action_steps=50,
    proj_width=1024,
    openpi_fp32_flow=True,
    pretrained_name_or_path=None,
    llm_backbone=dict(type='ConditionGemmaInferenceModel'),
    vision_backbone=dict(
        type='SigLIPViTBackboneInference',
        vision_backbone_id='siglip_224',
        openpi_stem_fp32=True),
    projector=dict(type='LinearProjectorInference', in_dim=1152, out_dim=2048),
    action_in_proj=dict(
        type='LinearProjectorInference', in_dim=32, out_dim=1024),
    action_out_proj=dict(
        type='LinearProjectorInference', in_dim=1024, out_dim=32),
    time_mlp_in=dict(
        type='LinearProjectorInference', in_dim=1024, out_dim=1024),
    time_mlp_out=dict(
        type='LinearProjectorInference', in_dim=1024, out_dim=1024),
    llm_expert=dict(
        type='ConditionGemmaInferenceModel', adarms_cond_dim=1024,
        use_adarms=True),
)

inference = dict(dataset=dict(transforms=[
    dict(
        type='NormalizeStatesAndActions',
        state_dim=None,
        state_key='proprio',
        action_key='action',
        norm_type='quantile',
        output_dtype='float32'),
    dict(type='PreparePromptWithState'),
    dict(
        type='ProcessPrompts',
        max_len=200,
        model_path='checkpoints/openpi_panthera_15000',
        tokenizer=dict(type='PaligemmaTokenizer')),
    dict(type='PadStatesAndActions', model_action_dim=32),
    dict(type='ResizeImagesWithPad', height=224, width=224, backend='pil'),
    dict(type='SimpleNormalizeImages'),
]))
