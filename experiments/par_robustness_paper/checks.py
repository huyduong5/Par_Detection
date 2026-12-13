import unittest
import numpy as np
from PIL import Image
import torch

from aq_visibility.model.attribute_query_decoder import AttributeQueryDecoder
from .model import GatedDecoder, image_statistics
from .pilot import consistency
from .protocol import HELD_OUT, perturb


class Checks(unittest.TestCase):
    def test_log_prior_zero_restores_baseline(self):
        base = AttributeQueryDecoder(5,32,num_heads=4).eval()
        new = GatedDecoder(base,True).eval()
        q,t = torch.randn(2,5,32),torch.randn(2,40,32)
        torch.testing.assert_close(new.layers[0](q,t,torch.zeros(2,5)),base.layers[0](q,t))

    def test_gate_uses_image_and_receives_gradient(self):
        decoder = GatedDecoder(AttributeQueryDecoder(5,32,num_heads=4),True).eval()
        decoder.statistics = image_statistics(torch.randn(2,3,25,25))
        t = torch.randn(2,40,32)
        z = decoder(t)
        z.square().mean().backward()
        self.assertGreater(decoder.quality.weight.grad.abs().sum().item(),0)
        first = decoder.last_gate.clone()
        decoder.statistics = decoder.statistics.roll(1,0)
        decoder(t)
        self.assertFalse(torch.equal(first,decoder.last_gate))

    def test_detach_and_mask(self):
        teacher,student = (torch.tensor([[2.,-3.]],requires_grad=True),
                           torch.tensor([[1.,1.]],requires_grad=True))
        consistency(teacher,student,torch.tensor([[1.,0.]])).backward()
        self.assertIsNone(teacher.grad)
        self.assertEqual(student.grad[0,1].item(),0.)
        self.assertNotEqual(student.grad[0,0].item(),0.)

    def test_degradation_is_deterministic_and_keeps_geometry(self):
        image = Image.fromarray(np.random.default_rng(42).integers(0,256,(17,9,3),dtype=np.uint8))
        constant = Image.new('RGB',image.size,(3,125,240))
        for tag in HELD_OUT:
            a = perturb(image,tag,'example.png')
            self.assertEqual(a.size,image.size)
            self.assertEqual(a.tobytes(),perturb(image,tag,'example.png').tobytes())
            self.assertEqual(constant.tobytes(),perturb(constant,tag,'example.png').tobytes())


if __name__=='__main__':
    unittest.main()
