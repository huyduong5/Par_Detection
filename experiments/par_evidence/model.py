"""One encoder, two evidence sources; no labels/teacher needed at inference."""
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ('B0', 'B1', 'B2', 'B3', 'B4', 'G0', 'G1', 'R0', 'R1', 'R2')
PAIRED = ('B3', 'B4', 'G0', 'G1', 'R0', 'R1', 'R2')


def image_statistics(images):
    x = images.detach().float().mean(1, keepdim=True)
    smooth = F.avg_pool2d(x, 5, 1, 2, count_include_pad=False)
    return torch.stack((x.std((1, 2, 3)), (x-smooth).abs().mean((1, 2, 3)),
                        (smooth[..., 1:]-smooth[..., :-1]).abs().mean((1, 2, 3)),
                        (smooth[..., 1:, :]-smooth[..., :-1, :]).abs().mean((1, 2, 3))), -1)


class QueryReader(nn.Module):
    def __init__(self, width, heads=4):
        super().__init__()
        self.qnorm, self.knorm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=0., batch_first=True)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width*2),
                                 nn.GELU(), nn.Linear(width*2, width))
        self.heads = heads

    def forward(self, query, tokens, bias=None):
        mask = None
        if bias is not None:
            mask = bias[:, None].expand(-1, self.heads, -1, -1).flatten(0, 1)
        kv = self.knorm(tokens)
        out = query + self.attention(self.qnorm(query), kv, kv, attn_mask=mask,
                                    need_weights=False)[0]
        return out + self.ffn(out)


def mix_logits(branch_logits, weights):
    if branch_logits.shape != weights.shape or branch_logits.shape[-1] != 2:
        raise ValueError('Expected aligned [batch, attribute, 2] logits and weights')
    return (branch_logits * weights).sum(-1)


class EvidencePAR(nn.Module):
    def __init__(self, encoder, num_attrs, variant, width=256, heads=4, warmup=5):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.encoder, self.variant, self.warmup = encoder, variant, warmup
        self.epoch = 0
        self.query = nn.Parameter(torch.randn(num_attrs, width)*.02)
        self.coarse = nn.Sequential(nn.LayerNorm(encoder.channels[0]),
                                    nn.Linear(encoder.channels[0], width))
        # B0 truly has one source, with no disconnected trainable detail branch.
        self.detail = None if variant == 'B0' else nn.Sequential(
            nn.LayerNorm(encoder.channels[1]), nn.Linear(encoder.channels[1], width))
        self.reader = QueryReader(width, heads)
        self.classifier = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        if variant in ('G0', 'G1'):
            self.gate_attr = nn.Linear(width, 1)
            self.gate_quality = nn.Linear(4, width, bias=False)
            nn.init.zeros_(self.gate_attr.weight)
            nn.init.constant_(self.gate_attr.bias, 3.)
        if variant in ('R1', 'R2'):
            self.router = nn.Sequential(nn.LayerNorm(width*2), nn.Linear(width*2, width),
                                        nn.GELU(), nn.Linear(width, 2))

    def forward(self, images, intervention='normal'):
        if intervention not in ('normal', 'average', 'shuffle', 'coarse', 'detail'):
            raise ValueError(intervention)
        coarse, detail = self.encoder(images)
        coarse = self.coarse(coarse)
        q = self.query[None].expand(len(images), -1, -1)
        if self.variant == 'B0':
            return {'logits': self.classifier(self.reader(q, coarse)).squeeze(-1)}
        detail = self.detail(detail)
        if self.variant.startswith('R'):
            c, d = self.reader(q, coarse), self.reader(q, detail)
            branches = torch.stack((self.classifier(c).squeeze(-1),
                                    self.classifier(d).squeeze(-1)), -1)
            router_logits = None
            if self.variant == 'R0' or self.epoch < self.warmup:
                weights = torch.full_like(branches, .5)
            else:
                router_logits = self.router(torch.cat((c, d), -1))
                weights = router_logits.softmax(-1)
            if intervention == 'shuffle':
                weights = weights.roll(1, 0)
            elif intervention == 'average':
                weights = torch.full_like(weights, .5)
            elif intervention in ('coarse', 'detail'):
                weights = torch.zeros_like(weights)
                weights[..., int(intervention == 'detail')] = 1.
            return {'logits': mix_logits(branches, weights), 'branch_logits': branches,
                    'routing_weights': weights, 'router_logits': router_logits}
        tokens = torch.cat((coarse, detail), 1)
        bias = None
        gates = None
        if self.variant in ('G0', 'G1'):
            stats = image_statistics(images)
            if self.variant == 'G0' or intervention == 'average':
                stats = torch.ones_like(stats)
            elif intervention == 'shuffle':
                stats = stats.roll(1, 0)
            score = self.gate_attr(q).squeeze(-1) + (
                q*self.gate_quality(stats.to(q.dtype))[:, None]).sum(-1)
            log_prior = F.logsigmoid(score)
            gates = log_prior.exp()
            bias = torch.cat((torch.zeros(*score.shape, coarse.shape[1], device=q.device),
                              log_prior[..., None].expand(-1, -1, detail.shape[1])), -1).to(q.dtype)
        return {'logits': self.classifier(self.reader(q, tokens, bias)).squeeze(-1),
                'fine_prior': gates}
