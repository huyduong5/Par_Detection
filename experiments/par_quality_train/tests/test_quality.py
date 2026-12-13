import json,tempfile,subprocess,sys,unittest
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader
from eopar.tests.test_interventions_extended import Images
from eopar.tests.test_verification import criterion
from experiments.par_quality_train.run import QualityDataset,classification_loss,specification
from experiments.par_quality_train.tests.resume_probe import Model

class QualityTests(unittest.TestCase):
    def test_train_only_degradation_and_label_integrity(self):
        for mode in ('clean','mixed'):
            ds=QualityDataset(Images(),mode,'val',size=32)
            self.assertTrue(all(ds[i]['scale']==1 for i in range(32)))
            self.assertEqual(ds[0]['labels'].tolist(),[1,0,1,0,1])
        ds=QualityDataset(Images(), 'mixed','train',size=32)
        self.assertEqual({ds[i]['scale'] for i in range(32)},{1,2,4,8})
        ds.epoch=1;self.assertTrue(any(ds[i]['scale']!=QualityDataset(Images(),'mixed','train',size=32)[i]['scale'] for i in range(32)))
        with self.assertRaises(ValueError):QualityDataset(Images(),'mixed','test')

    def test_shared_augmentation_and_clean_equivalence(self):
        clean=QualityDataset(Images(),'clean','train',size=32);mixed=QualityDataset(Images(),'mixed','train',size=32)
        matching=0
        for i in range(32):
            if mixed[i]['scale']==1:
                matching+=1;self.assertTrue(torch.equal(clean[i]['img_clean'],mixed[i]['img_clean']))
        self.assertGreater(matching,0)

    def test_workers_deterministic(self):
        ds=QualityDataset(Images(),'mixed','train',size=32)
        def collect(n):return {name:x for b in DataLoader(ds,batch_size=4,num_workers=n) for name,x in zip(b['imgname'],b['img_clean'])}
        a,b=collect(0),collect(2);self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))

    def test_classification_objective_is_exactly_existing_attr_loss(self):
        model=Model();crit=criterion();crit.use_visibility=False;crit.lambda_c=0;crit.lambda_v=0
        b=next(iter(DataLoader(QualityDataset(Images(),'clean','train',size=32),batch_size=4)))
        measured=classification_loss(model,crit,b,Images.attributes,torch.device('cpu'))
        logits=model(b['img_clean'],b['domain_token'],Images.attributes)['attr_logits']
        expected=crit.weighted_bce_loss(logits,b['labels'])+crit.asl_loss(logits,b['labels'])
        torch.testing.assert_close(measured,expected);measured.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_resume_in_fresh_process_includes_short_final_accumulation(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/'continuous.pth',Path(temp)/'resumed.pth'
            for path,epochs,resume in [(a,2,False),(b,1,False),(b,2,True)]:
                args=[sys.executable,'-m','experiments.par_quality_train.tests.resume_probe','--out',str(path),'--epochs',str(epochs)]
                if resume:args+=['--resume']
                subprocess.run(args,check=True,stdout=subprocess.DEVNULL)
            left,right=[torch.load(p,weights_only=False) for p in (a,b)]
            for k in left['model']:torch.testing.assert_close(left['model'][k],right['model'][k],rtol=0,atol=0)
            self.assertEqual(left['scheduler'],right['scheduler']);self.assertEqual(left['scaler'],right['scaler'])
            self.assertTrue(torch.equal(left['rng']['loader'],right['rng']['loader']))
            for i in left['opt']['state']:
                for k,v in left['opt']['state'][i].items():
                    if torch.is_tensor(v):self.assertTrue(torch.equal(v,right['opt']['state'][i][k]))
            self.assertEqual(left['opt']['param_groups'],right['opt']['param_groups'])

    def test_bounded_protocol(self):
        for mode in ('clean','mixed'):
            s=specification(mode);self.assertEqual(s['pilot_epochs'],5);self.assertEqual(s['schedule_epochs'],30)
            self.assertFalse(s['geometry_supervision']);self.assertFalse(s['observability'])
        with self.assertRaises(ValueError):specification('eopar')

    def test_worker_rechecks_process_availability_and_times_out(self):
        from unittest.mock import patch
        from experiments.par_quality_train.worker import wait_for_idle
        states=[]
        with patch('experiments.par_quality_train.worker.idle',side_effect=[False,True,True]) as check,patch('experiments.par_quality_train.worker.time.sleep'),patch('experiments.par_quality_train.worker.time.monotonic',return_value=0):
            wait_for_idle(0,10,states.append)
            self.assertEqual(check.call_count,3)
        with patch('experiments.par_quality_train.worker.idle',return_value=False),patch('experiments.par_quality_train.worker.time.monotonic',return_value=11):
            with self.assertRaises(TimeoutError):wait_for_idle(0,10,states.append)
