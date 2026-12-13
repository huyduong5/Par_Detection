import unittest,subprocess,sys
from unittest.mock import Mock,patch
from experiments.par_shared.supervisor import capacity,pressure_count,terminate
class PolicyTests(unittest.TestCase):
 def test_conservative_memory_admission(self):
  self.assertTrue(capacity(14940,8));self.assertTrue(capacity(14800,6))
  self.assertFalse(capacity(12287,8));self.assertTrue(capacity(12288,8))
  self.assertFalse(capacity(10239,6))
  for cap in (0,-1,True,float('nan'),13):
   with self.assertRaises(ValueError):capacity(20000,cap)
 def test_memory_pressure_requires_three_consecutive_samples(self):
  n=0
  for value in (1800,1900):n=pressure_count(n,value);self.assertLess(n,3)
  self.assertEqual(pressure_count(n,4096),0)
  self.assertEqual(pressure_count(n,None),3)
  self.assertEqual(pressure_count(0,2048),0)
 def test_termination_targets_only_own_child_group(self):
  child=Mock();child.pid=123456789;child.poll.return_value=None
  with patch('experiments.par_shared.supervisor.os.killpg') as kill:
   terminate(child);kill.assert_called_once_with(child.pid,__import__('signal').SIGTERM);child.wait.assert_called_once_with(timeout=20)

 def test_augmentation_control_requires_verified_degradation_gain(self):
  import tempfile,json,hashlib
  from pathlib import Path
  from experiments.par_shared.supervisor import augmentation_budget
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp)
   for mode,values in [('clean',[.7,.6,.5,.4]),('mixed',[.69,.65,.6,.55])]:
    folder=root/mode/'results';folder.mkdir(parents=True)
    marker=dict(state='COMPLETE',evidence={'mode':mode,'split':'val'},results={})
    for tag,value in zip(('clean','x2','x4','x8'),values):
     path=folder/f'val_{tag}.json';path.write_text(json.dumps({'par':{'mA':value}}));marker['results'][tag]=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/'complete.json').write_text(json.dumps(marker))
   result=augmentation_budget(root);self.assertTrue(result['eligible']);self.assertAlmostEqual(result['mean_degradation_gain_pp'],10);self.assertTrue(result['not_method_promotion'])
   (root/'mixed/results/val_x2.json').write_text('{}')
   with self.assertRaises(ValueError):augmentation_budget(root)
