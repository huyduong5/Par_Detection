import json
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
from aq_visibility.workflow.evidence import supervision, validate_pair_record, SCHEMA
from aq_visibility.workflow.transforms import StudyTransform
from aq_visibility.workflow.protocol import resolve, matrix
from aq_visibility.workflow.data import audit, build
from aq_visibility.metrics.metrics_aq import compute_metrics, visibility_metrics
from aq_visibility.losses.climpar_loss import CLIMPPARLoss
from aq_visibility.workflow.run import accumulation_divisor, rng_state, restore_rng


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.attrs=['Glasses','Shirt','Female']; self.mapping=dict(Glasses='head',Shirt='upper',Female='global')
        self.review=dict(state='reviewed',reviewer='human-a',regions={
            'head':dict(box=[0,0,10,5],geometry='valid',attributes={'Glasses':'visible'}),
            'upper':dict(box=[0,5,10,10],geometry='valid',attributes={'Shirt':'visible'})})

    def test_geometry_is_not_visibility(self):
        self.review['regions']['head']['attributes']['Glasses']='uncertain'
        t,v,c=supervision(self.attrs,self.mapping,self.review,np.zeros((10,10)))
        np.testing.assert_equal(v,[0,1,0]); np.testing.assert_equal(c,[0,1,0])

    def test_mask_overlap_not_region_name(self):
        mask=np.zeros((10,10)); mask[:5]=1
        t,v,c=supervision(self.attrs,self.mapping,self.review,mask)
        np.testing.assert_equal(t,[0,1,0]); np.testing.assert_equal(v,[1,1,0]); np.testing.assert_equal(c,[0,1,0])
        mask[5,0]=1
        _,_,c=supervision(self.attrs,self.mapping,self.review,mask)
        self.assertEqual(c[1],0)

    def test_invalid_crop_and_pending(self):
        self.review['regions']['head']['box']=[0,-1,10,5]
        with self.assertRaises(ValueError): supervision(self.attrs,self.mapping,self.review,np.zeros((10,10)))
        self.review['state']='pending'
        _,v,c=supervision(self.attrs,self.mapping,self.review,np.zeros((10,10)))
        self.assertEqual(v.sum()+c.sum(),0)

    def test_pair_partition_and_provenance(self):
        r=dict(source_id='x',partition='train',review_sha256='r',source_sha256='s',mask_rel_path='mask',
            vis_target=[1],vis_valid=[1],consist_mask=[1])
        validate_pair_record(r,'x','train',1)
        with self.assertRaises(ValueError): validate_pair_record(r,'x','test',1)
        r['vis_valid']=[0]
        with self.assertRaises(ValueError): validate_pair_record(r,'x','train',1)

    def test_shared_transform(self):
        image=Image.fromarray(np.arange(20*30*3,dtype=np.uint8).reshape(20,30,3))
        transform=StudyTransform(True,32,32)
        for _ in range(10):
            a,b=transform.pair(image,image)
            torch.testing.assert_close(a,b,rtol=0,atol=0)
        self.assertEqual(image.size,(30,20))


class LossMetricsTests(unittest.TestCase):
    def test_kl_detaches_and_l1_does_not(self):
        for method,detach in ((CLIMPPARLoss.consistency_loss_sg,True),(CLIMPPARLoss.consistency_loss,False)):
            clean=torch.tensor([[2.,-3.]],requires_grad=True); occ=torch.tensor([[-2.,4.]],requires_grad=True)
            loss=method(clean,occ,torch.tensor([[1.,0.]])); loss.backward()
            self.assertEqual(clean.grad is None,detach); self.assertEqual(occ.grad[0,1],0)
            self.assertGreater(abs(float(occ.grad[0,0])),0)
            self.assertAlmostEqual(float(method(clean,clean,torch.ones_like(clean))),0,places=6)

    def test_unknown_visibility_nan_excluded(self):
        pred=torch.tensor([[.5,.5]],requires_grad=True)
        loss=CLIMPPARLoss.visibility_loss(pred,torch.tensor([[1.,float('nan')]]),torch.tensor([[1.,0.]]))
        loss.backward(); self.assertTrue(torch.isfinite(loss)); self.assertEqual(pred.grad[0,1],0)
        z=torch.tensor([[1000.,-1000.]],requires_grad=True)
        for method in (CLIMPPARLoss.consistency_loss_sg,CLIMPPARLoss.consistency_loss):
            self.assertTrue(torch.isfinite(method(z,-z,torch.ones_like(z))))
            self.assertEqual(float(method(z,-z,torch.zeros_like(z))),0)

    def test_standard_metrics_and_missing(self):
        y=np.array([[1,0],[1,1],[0,1]])
        p=np.array([[.5,.9],[.9,.1],[.1,.9]])
        m=compute_metrics(p,y)
        self.assertAlmostEqual(m['accuracy'],.5)
        self.assertAlmostEqual(m['f1'],(0+2/3+1)/3)
        self.assertNotEqual(m['f1'],m['legacy_harmonic_mean_f1'])
        self.assertIsNone(compute_metrics(np.empty((0,2)),np.empty((0,2)))['mA'])
        v=visibility_metrics(np.array([.2,.5,.8]),np.array([0,.5,1]),np.ones(3))
        self.assertEqual(v['vis_binary_support'],2); self.assertEqual(v['vis_auc'],1)
        self.assertIsNone(visibility_metrics(np.array([.2]),np.array([.5]),np.ones(1))['vis_auc'])

    def test_accumulation_tail(self):
        # Independent analytical expected updates for 5 microbatches in groups of 3.
        p=torch.nn.Parameter(torch.tensor(0.)); opt=torch.optim.SGD([p],lr=1.)
        for i,target in enumerate([1.,2.,3.,4.,5.]):
            (p*target/accumulation_divisor(i,5,3)).backward()
            if (i+1)%3==0 or i==4: opt.step(); opt.zero_grad()
        self.assertAlmostEqual(float(p),-6.5)

    def test_rng_resume(self):
        state=rng_state(); expected=torch.rand(5); restore_rng(state)
        torch.testing.assert_close(torch.rand(5),expected)

    def test_matrix(self):
        self.assertEqual(len(matrix()),21)
        c3,c4,kl=resolve('M3'),resolve('M4'),resolve('C4b-KL')
        self.assertEqual(c3.lambda_c,0); self.assertEqual(c4.lambda_c,kl.lambda_c)
        self.assertEqual(kl.consistency_type,'sg_bce'); self.assertTrue(resolve('C2-Aug').use_occ_aug)


class AuditTests(unittest.TestCase):
    def test_pixel_duplicate_detected_across_names(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('a.png','b.png','c.png'): Image.new('RGB',(2,2),'red').save(root/name)
            info=SimpleNamespace(image_name=['a.png','b.png','c.png'],label=np.zeros((3,57)),
                attributes=[str(i) for i in range(57)],partition={s:np.array([i]) for i,s in enumerate(('train','val','test'))})
            with (root/'data.pkl').open('wb') as f: pickle.dump(info,f)
            report=audit(root/'data.pkl',root)
            self.assertFalse(report['passed']); self.assertEqual(len(report['cross_split_pixel_duplicates']),2)



class PipelineTests(unittest.TestCase):
    def test_reviewed_builder_loader_and_unpaired_masks(self):
        from aq_visibility.workflow.protocol import sha, dump
        from aq_visibility.dataset.occlusion_dataset import OcclusionPairDataset
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); attrs=['Glasses','Shirt']
            for j,name in enumerate(('a.png','b.png','c.png','d.png')):
                Image.new('RGB',(10,10),(30*j,70,90)).save(root/name)
            info=SimpleNamespace(image_name=['a.png','b.png','c.png','d.png'],label=np.zeros((4,2)),attributes=attrs,
                partition={'train':np.array([0,1]),'val':np.array([2]),'test':np.array([3])})
            pkl=root/'split.pkl'
            with pkl.open('wb') as f:pickle.dump(info,f)
            mapping=root/'map.json';dump(mapping,{'Glasses':'head','Shirt':'upper'})
            reviews=root/'reviews.json'
            dump(reviews,dict(schema='aq.evidence_review.v1',split_sha256=sha(pkl),records=[dict(
                source_id='a.png',partition='train',source_sha256=sha(root/'a.png'),state='reviewed',reviewer='a',
                regions={'head':dict(box=[0,0,10,5],geometry='valid',attributes={'Glasses':'visible'}),
                         'upper':dict(box=[0,5,10,10],geometry='valid',attributes={'Shirt':'visible'})})]))
            build(pkl,root,mapping,reviews,root/'pairs')
            ds=OcclusionPairDataset(str(pkl),str(root/'pairs/occlusion_pairs_train.pkl'),img_dir=str(root),
                split='train',transform=StudyTransform(True,16,16))
            a,b=ds[0],ds[1]
            self.assertTrue(a['paired']);self.assertFalse(b['paired'])
            self.assertEqual(float(a['vis_valid'].sum()),2)
            self.assertEqual(float(b['vis_valid'].sum()+b['consist_mask'].sum()),0)
            self.assertFalse(torch.equal(a['img_clean'],a['img_occ']))
            with self.assertRaises(ValueError):
                OcclusionPairDataset(str(pkl),str(root/'pairs/occlusion_pairs_train.pkl'),img_dir=str(root),split='val')

    def test_checkpoint_resume_matches_uninterrupted(self):
        from aq_visibility.workflow.run import save_checkpoint, seed_all
        seed_all(4)
        model=torch.nn.Sequential(torch.nn.Linear(3,2),torch.nn.Dropout(.2))
        optimizer=torch.optim.AdamW(model.parameters(),lr=.01)
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1/(step+1))
        scaler=torch.amp.GradScaler('cuda',enabled=False)
        generator=torch.Generator().manual_seed(4)
        def step():
            x=torch.randn(4,3); optimizer.zero_grad()
            loss=model(x).square().mean();loss.backward();optimizer.step();scheduler.step()
        step()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'latest.pth'
            save_checkpoint(path,model,optimizer,scheduler,scaler,1,.5,{'test':True},generator)
            step(); expected={k:v.clone() for k,v in model.state_dict().items()}
            ckpt=torch.load(path,weights_only=False)
            model.load_state_dict(ckpt['model']);optimizer.load_state_dict(ckpt['optimizer'])
            scheduler.load_state_dict(ckpt['scheduler']);scaler.load_state_dict(ckpt['scaler'])
            restore_rng(ckpt['rng']);generator.set_state(ckpt['loader_rng']);step()
            for k,v in model.state_dict().items():torch.testing.assert_close(v,expected[k],rtol=0,atol=0)

    def test_repair_preserves_test_without_transfer(self):
        from aq_visibility.workflow.data import repair,load_split
        from aq_visibility.workflow.protocol import dump
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for name in ('a.png','b.png','c.png'):Image.new('RGB',(2,2),'red').save(root/name)
            info=SimpleNamespace(image_name=['a.png','b.png','c.png'],label=np.zeros((3,57)),
                attributes=[str(i) for i in range(57)],partition={s:np.array([i]) for i,s in enumerate(('train','val','test'))})
            with (root/'data.pkl').open('wb') as f:pickle.dump(info,f)
            dump(root/'audit.json',audit(root/'data.pkl',root))
            repair(root/'data.pkl',root/'audit.json',root/'fixed.pkl')
            _,_,parts=load_split(root/'fixed.pkl')
            self.assertEqual(parts,{'test':['c.png'],'val':[],'train':[]})
            self.assertTrue(audit(root/'fixed.pkl',root)['passed'])


class ProvenanceTests(unittest.TestCase):
    def test_source_inventory_nonempty(self):
        from aq_visibility.workflow.protocol import source_hashes
        result=source_hashes(Path(__file__).resolve().parents[2])
        self.assertIn('aq_visibility/workflow/run.py',result)
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):source_hashes(Path(folder))

    def test_enabled_auxiliary_cannot_silently_disappear(self):
        criterion=CLIMPPARLoss(config=resolve('C3'))
        with self.assertRaises(ValueError):criterion(torch.zeros(2,57),torch.zeros(2,57),{})

if __name__=='__main__': unittest.main()
