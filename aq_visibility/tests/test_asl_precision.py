import unittest

import torch

from aq_visibility.losses.climpar_loss import AsymmetricLoss


class ASLPrecisionTests(unittest.TestCase):
    def test_half_extreme_logits_have_finite_loss_and_gradients(self):
        for labels in ([[0., 1.]], [[1., 0.]]):
            x = torch.tensor([[-100., 100.]], dtype=torch.float16, requires_grad=True)
            y = torch.tensor(labels)
            loss = AsymmetricLoss()(x, y)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            self.assertTrue(torch.isfinite(x.grad).all())

    def test_half_matches_float_reference(self):
        x = torch.tensor([[-20., 20., -2., 2.]], dtype=torch.float16, requires_grad=True)
        y = torch.tensor([[0., 1., 1., 0.]])
        loss = AsymmetricLoss()(x, y)
        reference = AsymmetricLoss()(x.detach().float(), y)
        torch.testing.assert_close(loss, reference)


if __name__ == '__main__':
    unittest.main()
