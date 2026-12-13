import unittest
import torch
from eopar.models.weights import canonical_vmamba_state,checked_state

class MigrationTests(unittest.TestCase):
    def test_all_documented_names_and_tensor_identity(self):
        pairs={'patch_embed.proj.weight':'patch_embed.0.weight',
               'patch_embed.norm.bias':'patch_embed.2.bias',
               'layers.2.blocks.10.ln_1.weight':'layers.2.blocks.10.norm.weight',
               'layers.2.blocks.10.self_attention.A_logs':'layers.2.blocks.10.op.A_logs',
               'layers.1.downsample.norm.weight':'layers.1.downsample.1.weight',
               'layers.1.downsample.reduction.weight':'layers.1.downsample.2.weight',
               'norm.weight':'classifier.norm.weight',
               'head.bias':'classifier.head.bias'}
        state={old:torch.randn(2,3) for old in pairs};mapped=canonical_vmamba_state(state)
        self.assertEqual(set(mapped),set(pairs.values()))
        for old,new in pairs.items():self.assertIs(mapped[new],state[old])
        self.assertEqual(set(state),set(pairs))
    def test_canonical_is_idempotent(self):
        state={'patch_embed.0.weight':torch.ones(1),'layers.0.blocks.0.norm.bias':torch.zeros(1),'classifier.head.weight':torch.ones(2)}
        mapped=canonical_vmamba_state(state)
        self.assertEqual(set(mapped),set(state))
        for key in state:self.assertIs(mapped[key],state[key])
    def test_collision_rejected(self):
        with self.assertRaises(ValueError):canonical_vmamba_state({'norm.weight':torch.ones(1),'classifier.norm.weight':torch.ones(1)})
    def test_unknown_missing_and_wrong_shape_still_fail(self):
        model=torch.nn.Linear(2,3)
        for state in ({},{'weight':torch.ones(1,2),'bias':torch.zeros(3)},dict(model.state_dict(),unknown=torch.ones(1))):
            with self.assertRaises(ValueError):checked_state(model,canonical_vmamba_state(state))

if __name__=='__main__':unittest.main()
