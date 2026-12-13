"""Attribute-specific fine-token log prior in AQ cross-attention."""
import torch
from torch import nn

from aq_visibility.model.attribute_query_decoder import AttributeQueryDecoder, _CrossAttnBlock


def image_statistics(images):
    x = images.detach().float().mean(dim=1, keepdim=True)
    smooth = torch.nn.functional.avg_pool2d(x, 5, stride=1, padding=2, count_include_pad=False)
    dx, dy = smooth[..., 1:]-smooth[..., :-1], smooth[..., 1:, :]-smooth[..., :-1, :]
    return torch.stack((x.std(dim=(1, 2, 3)), (x-smooth).abs().mean((1, 2, 3)),
                        dx.abs().mean((1, 2, 3)), dy.abs().mean((1, 2, 3))), dim=-1)


class PriorBlock(_CrossAttnBlock):
    def forward(self, queries, vision_tokens, log_prior=None):
        if log_prior is None:
            return super().forward(queries, vision_tokens)
        batch, attrs, width = queries.shape
        tokens = vision_tokens.size(1)
        q = self.q_proj(self.norm_q(queries)).reshape(batch, attrs, self.num_heads, self.head_dim)
        kv = self.norm_kv(vision_tokens)
        k = self.k_proj(kv).reshape(batch, tokens, self.num_heads, self.head_dim)
        v = self.v_proj(kv).reshape(batch, tokens, self.num_heads, self.head_dim)
        logits = (q.transpose(1, 2) @ k.permute(0, 2, 3, 1))*self.scale
        coarse = logits[..., :32]
        fine = logits[..., 32:] + log_prior[:, None, :, None].to(logits.dtype)
        weights = self.dropout(torch.cat((coarse, fine), dim=-1).softmax(dim=-1))
        out = (weights @ v.transpose(1, 2)).transpose(1, 2).reshape(batch, attrs, width)
        residual = queries+self.out_proj(out)
        return residual+self.ffn(self.norm_ffn(residual))


class GatedDecoder(AttributeQueryDecoder):
    def __init__(self, old, dynamic):
        width = old.query_embed.shape[-1]
        heads = old.layers[0].num_heads
        super().__init__(old.num_attrs, width, len(old.layers), heads, old.text_bias_scale)
        self.layers = nn.ModuleList(PriorBlock(width, heads) for _ in old.layers)
        self.load_state_dict(old.state_dict(), strict=True)
        # Same parameter count and initialization for both gate variants.
        self.attribute = nn.Linear(width, 1)
        self.quality = nn.Linear(4, width, bias=False)
        nn.init.zeros_(self.attribute.weight)
        nn.init.constant_(self.attribute.bias, 3.)
        self.dynamic = dynamic
        self.statistics = None
        self.last_gate = None

    def forward(self, vision_tokens, text_attr_init=None):
        if vision_tokens.size(1)<=32 or self.statistics is None:
            raise ValueError('Expected multiscale tokens and current-image statistics')
        batch = vision_tokens.shape[0]
        q = self.query_embed.unsqueeze(0).expand(batch, -1, -1)
        initial = q if text_attr_init is None else q+self.text_bias_scale*text_attr_init
        quality = self.statistics if self.dynamic else torch.ones_like(self.statistics)
        # Attribute-specific interaction, with a trainable reference in P0.
        score = self.attribute(q).squeeze(-1) + (q*self.quality(quality)[:, None, :]).sum(-1)
        log_prior = torch.nn.functional.logsigmoid(score.float())
        self.last_gate = log_prior.detach().exp()
        for layer in self.layers:
            initial = layer(initial, vision_tokens, log_prior)
        return initial


class GateModel(nn.Module):
    def __init__(self, model, dynamic):
        super().__init__()
        self.model = model
        old = model.baseline.query_decoder
        model.baseline.query_decoder = GatedDecoder(old, dynamic)

    def forward(self, images, domain, attributes, statistics=None):
        decoder = self.model.baseline.query_decoder
        decoder.statistics = image_statistics(images) if statistics is None else statistics
        try:
            return self.model(images, domain, attributes)
        finally:
            decoder.statistics = None
