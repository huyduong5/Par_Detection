"""Explicit baseline/AQ construction with identical common initial parameters."""
from contextlib import contextmanager
from copy import deepcopy
import torch


@contextmanager
def strict_encoders(module):
    from aq_visibility.workflow.encoders import VMambaVisionEncoder, MambaTextEncoder
    old = module.VMambaVisionEncoder, module.MambaTextEncoder
    module.VMambaVisionEncoder, module.MambaTextEncoder = VMambaVisionEncoder, MambaTextEncoder
    try:
        yield
    finally:
        module.VMambaVisionEncoder, module.MambaTextEncoder = old


def build_model(config):
    from aq_visibility.model import climp_par as aq
    c = deepcopy(config)
    c.use_visibility = True
    c.use_multiscale = False
    c.use_attr_queries = True
    c.use_background = False
    torch.manual_seed(config.seed)
    with strict_encoders(aq):
        reference = aq.CLIMPPAR(c, num_attrs=57)
    if config.variant_id in ('C0','C1'):
        from _my_model_8.model import climp_par as base
        torch.manual_seed(config.seed)
        with strict_encoders(base):
            model = base.CLIMPPAR(config)
        source = reference.state_dict()
        common = {k:v for k,v in source.items() if k in model.state_dict() and model.state_dict()[k].shape == v.shape}
        model.load_state_dict(common, strict=False)
        del reference
    else:
        model = reference
        model.config = config
        model.use_visibility = config.use_visibility
        model.query_heads.use_visibility = config.use_visibility
        if not config.use_visibility:
            del model.query_heads.vis_head
        if config.use_multiscale:
            from aq_visibility.model.multiscale import MultiScaleTokenizer, vmamba_stage_channels
            from aq_visibility.model.vision_encoder import VMAMBA_CONFIGS
            torch.manual_seed(config.seed + 1000)
            model.use_multiscale = True
            model.ms_stage_index = config.ms_stage_index
            model.ms_tokenizer = MultiScaleTokenizer(
                vmamba_stage_channels(VMAMBA_CONFIGS[config.vmamba_variant]['dims'], config.ms_stage_index),
                config.embed_dim, (config.ms_pool_h, config.ms_pool_w))
        if config.use_background:
            # Construct the optional branch exactly as in the existing architecture.
            from aq_visibility.model.background_encoder import BackgroundEncoder
            torch.manual_seed(config.seed + 2000)
            from pathlib import Path
            if not Path(config.background_ckpt).is_file():
                raise FileNotFoundError('Background ablation requires its pretrained checkpoint')
            model.background_encoder = BackgroundEncoder(embed_dim=config.embed_dim, checkpoint_path=config.background_ckpt)
            from aq_visibility.workflow.weights import checked_state
            state=torch.load(config.background_ckpt,map_location='cpu',weights_only=False)
            state=state.get('model_state_dict',state)
            checked_state(model.background_encoder.backbone,{k:v for k,v in state.items() if not k.startswith('fc.')})
            model.bg_to_domain = torch.nn.Sequential(torch.nn.Linear(config.embed_dim, config.embed_dim),
                torch.nn.GELU(), torch.nn.Linear(config.embed_dim, 32 * config.embed_dim))
            model.use_background = True
    model.pretrained_files = dict(model.vision_encoder.pretrained_files, **model.text_encoder.pretrained_files)
    if config.use_background:
        from aq_visibility.workflow.protocol import sha
        model.pretrained_files[str(Path(config.background_ckpt).resolve())] = sha(config.background_ckpt)
    return model
