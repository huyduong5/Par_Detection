import tempfile,unittest,subprocess,sys
from pathlib import Path
import torch
from experiments.par_quality_continue.run import lr_multiplier
class ContinuationTests(unittest.TestCase):
 def test_schedule_keeps_original_30_epoch_horizon(self):
  for step,want in [(0,0),(10,.5),(20,1),(160,.5),(300,0),(400,0)]:self.assertAlmostEqual(lr_multiplier(step,10),want,places=12)
  # Actual pilot uses ceil(1894/4)=474 optimizer steps per epoch.
  self.assertGreater(lr_multiplier(5*474,474),.9)
  self.assertNotEqual(lr_multiplier(5*474,474),lr_multiplier(0,474))
 def test_epoch6_fresh_process_matches_continuous_6_epochs(self):
  with tempfile.TemporaryDirectory() as tmp:
   a,b=Path(tmp)/'continuous.pth',Path(tmp)/'resumed.pth'
   for path,epochs,resume in [(a,6,False),(b,5,False),(b,6,True)]:
    args=[sys.executable,'-m','experiments.par_quality_continue.tests.resume_probe','--mode','mixed','--out',str(path),'--epochs',str(epochs)]
    if resume:args+=['--resume']
    subprocess.run(args,check=True,stdout=subprocess.DEVNULL)
   x,y=[torch.load(p,weights_only=False) for p in (a,b)]
   for k in x['model']:self.assertTrue(torch.equal(x['model'][k],y['model'][k]))
   self.assertEqual(x['scheduler'],y['scheduler']);self.assertEqual(x['scaler'],y['scaler'])
   self.assertTrue(torch.equal(x['rng']['loader'],y['rng']['loader']));self.assertTrue(torch.equal(x['rng']['torch'],y['rng']['torch']))
   for i in x['optimizer']['state']:
    for k,v in x['optimizer']['state'][i].items():
     if torch.is_tensor(v):self.assertTrue(torch.equal(v,y['optimizer']['state'][i][k]))
   self.assertEqual(x['optimizer']['param_groups'],y['optimizer']['param_groups'])
