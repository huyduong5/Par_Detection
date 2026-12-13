import copy,unittest
import torch
from torch import nn
from torch.amp import GradScaler
from torch.utils.data import DataLoader
from eopar.tests.test_interventions_extended import Images
from experiments.par_quality_train.run import QualityDataset
from experiments.par_quality_recovery.amp import update,next_streak,audit_steps

class AmpRecoveryTests(unittest.TestCase):
 def make(self,enabled=True):
  torch.manual_seed(42);m=nn.Linear(2,1);o=torch.optim.AdamW(m.parameters(),lr=.001);s=torch.optim.lr_scheduler.LambdaLR(o,lambda n:1/(n+1));g=GradScaler('cpu',init_scale=8,enabled=enabled);return m,o,s,g
 def test_overflow_skips_weights_momentum_lr_then_recovers(self):
  m,o,s,g=self.make();x=torch.ones(3,2);before={n:p.clone() for n,p in m.named_parameters()}
  g.scale(m(x).square().mean()).backward();m.weight.grad[0,0]=float('inf');r=update(m,o,s,g)
  self.assertTrue(r['skipped']);self.assertEqual(g.get_scale(),4);self.assertEqual(s.last_epoch,0);self.assertEqual(len(o.state),0)
  self.assertTrue(all(torch.equal(p,before[n]) for n,p in m.named_parameters()))
  g.scale(m(x).square().mean()).backward();r=update(m,o,s,g);self.assertFalse(r['skipped']);self.assertEqual(s.last_epoch,1)
  self.assertTrue(any(not torch.equal(p,before[n]) for n,p in m.named_parameters()));self.assertEqual(audit_steps({'optimizer':o.state_dict(),'scheduler':s.state_dict()}),1)
 def test_nan_also_skips_but_fp32_nonfinite_is_fatal(self):
  for enabled in (True,False):
   m,o,s,g=self.make(enabled);g.scale(m(torch.ones(2,2)).sum()).backward();m.bias.grad.fill_(float('nan'))
   if enabled:self.assertTrue(update(m,o,s,g)['skipped'])
   else:
    with self.assertRaises(FloatingPointError):update(m,o,s,g)
 def test_missing_gradient_remains_fatal(self):
  m,o,s,g=self.make();g.scale(m(torch.ones(2,2)).sum()).backward();m.bias.grad=None
  with self.assertRaises(FloatingPointError):update(m,o,s,g)
 def test_repeated_overflow_stops_and_success_resets(self):
  streak=0
  for _ in range(7):streak=next_streak(streak,True)
  self.assertEqual(next_streak(streak,False),0)
  with self.assertRaises(FloatingPointError):next_streak(streak,True)
 def test_resume_after_skip_keeps_optimizer_scheduler_scaler(self):
  m,o,s,g=self.make();x=torch.ones(2,2);g.scale(m(x).sum()).backward();m.bias.grad.fill_(float('inf'));update(m,o,s,g)
  state=copy.deepcopy(dict(model=m.state_dict(),opt=o.state_dict(),scheduler=s.state_dict(),scaler=g.state_dict()))
  clone,co,cs,cg=self.make();clone.load_state_dict(state['model']);co.load_state_dict(state['opt']);cs.load_state_dict(state['scheduler']);cg.load_state_dict(state['scaler'])
  for model,opt,sch,scaler in [(m,o,s,g),(clone,co,cs,cg)]:scaler.scale(model(x).sum()).backward();update(model,opt,sch,scaler)
  for n,p in m.named_parameters():self.assertTrue(torch.equal(p,dict(clone.named_parameters())[n]))
  self.assertEqual(s.state_dict(),cs.state_dict());self.assertEqual(g.state_dict(),cg.state_dict())
 def test_workers_8_prefetch_4_preserve_order_and_tensors(self):
  for mode in ('clean','mixed'):
   ds=QualityDataset(Images(),mode,'train',size=32);ds.epoch=8
   def read(workers):
    args=dict(batch_size=5,shuffle=True,num_workers=workers,generator=torch.Generator().manual_seed(77))
    if workers:args['prefetch_factor']=4
    return [(name,x.clone(),int(scale)) for batch in DataLoader(ds,**args) for name,x,scale in zip(batch['imgname'],batch['img_clean'],batch['scale'])]
   left,right=read(0),read(8)
   self.assertEqual([x[0] for x in left],[x[0] for x in right]);self.assertEqual([x[2] for x in left],[x[2] for x in right])
   self.assertTrue(all(torch.equal(a[1],b[1]) for a,b in zip(left,right)))
