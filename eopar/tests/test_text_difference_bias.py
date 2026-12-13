"""Regression: no AdamW updates from numerically cancelled text shifts."""
import copy
from types import SimpleNamespace
import unittest
import torch
from torch import nn
from eopar.models.adapter import EOPAR

class TextDifferenceBaseline(nn.Module):
    def __init__(self,query=True,global_weight=0.):
        super().__init__();self.use_attr_queries=query
        self.config=SimpleNamespace(global_contrastive_weight=global_weight,finegrained_contrastive_weight=0.)
        self.text_encoder=nn.Module();self.text_encoder.norm=nn.LayerNorm(4)
        self.text_encoder.projection=nn.Linear(4,4)
        self.cross_mamba=nn.Linear(4,4)
    def features(self,x):
        style=x.roll(1,-1)
        e=self.text_encoder
        return e.projection(e.norm(x))-e.projection(e.norm(style))
    def forward(self,x,t,a):
        feat=self.features(x)
        return feat[:,:2],{'query_feats':feat[:,None,:].expand(-1,2,-1)}

class TextBiasTests(unittest.TestCase):
    def test_shifts_cancel_in_double_precision_gradient(self):
        torch.manual_seed(1);base=TextDifferenceBaseline().double();x=torch.randn(3,4,dtype=torch.float64)
        base.features(x).square().sum().backward()
        for module in (base.text_encoder.norm,base.text_encoder.projection):
            torch.testing.assert_close(module.bias.grad,torch.zeros_like(module.bias),atol=1e-12,rtol=0.)
        self.assertGreater(float(base.text_encoder.norm.weight.grad.norm()),1e-6)
        self.assertGreater(float(base.text_encoder.projection.weight.grad.norm()),1e-6)
    def test_freezing_preserves_logits_and_checkpoint_values(self):
        torch.manual_seed(2);base=TextDifferenceBaseline().eval();x=torch.randn(3,4);before=base(x,None,None)[0].detach().clone();state=copy.deepcopy(base.state_dict())
        wrapped=EOPAR(base,4,enabled=False).eval()
        self.assertTrue(torch.equal(before,wrapped(x,None,None)['attr_logits']))
        for key,value in state.items():self.assertTrue(torch.equal(value,base.state_dict()[key]))
        self.assertFalse(base.text_encoder.norm.bias.requires_grad)
        self.assertFalse(base.text_encoder.projection.bias.requires_grad)
    def test_optimizer_keeps_shifts_fixed_and_updates_active_weights(self):
        torch.manual_seed(3);base=TextDifferenceBaseline();wrapped=EOPAR(base,4,enabled=False)
        before=[m.bias.detach().clone() for m in (base.text_encoder.norm,base.text_encoder.projection)];weight=base.text_encoder.projection.weight.detach().clone()
        opt=torch.optim.AdamW((p for p in wrapped.parameters() if p.requires_grad),lr=.01)
        wrapped(torch.randn(3,4),None,None)['attr_logits'].square().sum().backward();opt.step()
        for expected,module in zip(before,(base.text_encoder.norm,base.text_encoder.projection)):
            self.assertIsNone(module.bias.grad);self.assertTrue(torch.equal(expected,module.bias))
        self.assertFalse(torch.equal(weight,base.text_encoder.projection.weight))
    def test_other_paths_keep_trainable_shifts(self):
        for query,global_weight in [(False,0.),(True,.1)]:
            base=TextDifferenceBaseline(query,global_weight);EOPAR(base,4,enabled=False)
            self.assertTrue(base.text_encoder.norm.bias.requires_grad)
            self.assertTrue(base.text_encoder.projection.bias.requires_grad)

if __name__=='__main__':unittest.main()
