"""Masked fixed-training-frequency classification and detached utility targets."""
import torch
from torch import nn
from torch.nn import functional as F


def masked_mean(values, valid):
    return torch.where(valid, values, torch.zeros_like(values)).sum()/valid.sum().clamp_min(1)


def utility_target(branch_losses, temperature):
    if temperature <= 0:
        raise ValueError('temperature must be positive')
    return (-branch_losses.detach().float()/temperature).softmax(-1)


class Classification(nn.Module):
    def __init__(self, pos_weight, kind='weighted_bce_asl'):
        super().__init__()
        if kind not in ('bce', 'weighted_bce', 'asl', 'weighted_bce_asl'):
            raise ValueError(kind)
        self.kind = kind
        weight = torch.as_tensor(pos_weight, dtype=torch.float32)
        if not torch.isfinite(weight).all() or (weight <= 0).any():
            raise ValueError('Invalid train-only weights')
        self.register_buffer('pos_weight', weight)

    def elements(self, logits, y):
        z, y = logits.float(), y.float()
        pw = self.pos_weight if 'weighted' in self.kind else None
        bce = F.binary_cross_entropy_with_logits(z, y, pos_weight=pw, reduction='none')
        if self.kind in ('bce', 'weighted_bce'):
            return bce
        p, n = z.sigmoid(), (1-z.sigmoid()+.05).clamp(max=1)
        asl = -(y*p.clamp_min(1e-8).log()+(1-y)*n.clamp_min(1e-8).log()) * (
            1-(y*p+(1-y)*n)).pow(y+4*(1-y))
        return asl if self.kind == 'asl' else bce+asl


def single_loss(out, y, valid, criterion, variant, temperature=1., routing_weight=.1):
    parts = {'classification': masked_mean(criterion.elements(out['logits'], y), valid)}
    loss = parts['classification']
    if 'branch_logits' in out:
        branches = torch.stack([criterion.elements(out['branch_logits'][..., j], y)
                                for j in range(2)], -1)
        parts['branches'] = masked_mean(branches.mean(-1), valid)
        loss = loss + parts['branches']
        if variant == 'R2' and out['router_logits'] is not None:
            target = utility_target(branches, temperature)
            ce = -(target*out['router_logits'].float().log_softmax(-1)).sum(-1)
            parts['routing'] = masked_mean(ce, valid)
            loss = loss + routing_weight*parts['routing']
    return loss, parts


def consistency(teacher_logits, student_logits, valid, temperature=1.):
    p = (teacher_logits.detach().float()/temperature).sigmoid()
    entropy = F.binary_cross_entropy_with_logits(teacher_logits.detach().float()/temperature,
                                                 p, reduction='none')
    cross = F.binary_cross_entropy_with_logits(student_logits.float()/temperature, p, reduction='none')
    return masked_mean(cross-entropy, valid)*temperature**2


def paired_loss(first, second, y, valid, criterion, config, teacher_logits=None):
    args = (y, valid, criterion, config['variant'], config['temperature'], config['routing_weight'])
    loss, parts = single_loss(first, *args)
    if second is not None:
        other, _ = single_loss(second, *args)
        loss = (loss+other)/2
        if config['variant'] != 'B3':
            parts['consistency'] = consistency(first['logits'], second['logits'], valid)
            loss = loss+.1*parts['consistency']
    if teacher_logits is not None:
        if second is None:
            raise ValueError('Distillation requires paired training')
        parts['distillation'] = consistency(teacher_logits, second['logits'], valid, 2.)
        loss = loss+config['kd_weight']*parts['distillation']
    return loss, parts
