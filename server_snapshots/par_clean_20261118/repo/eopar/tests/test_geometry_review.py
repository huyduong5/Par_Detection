"""Synthetic fixtures only: no test answer is an annotation of real data."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
import torch
from PIL import Image
from eopar.datasets.geometry import REGIONS, bands_for, sha, read_geometry, verify_sources, require_coverage
from eopar.datasets.interventions import InterventionDataset
from eopar.operations.compile_geometry import agreement, compile_geometry
from eopar.tests.test_interventions_extended import Images
from eopar.losses.objective import objective


class TestReviewedGeometry(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.mapping = self.root / 'map.json'
        self.mapping.write_text(json.dumps(dict(zip(Images.attributes, [*REGIONS, 'global']))))

    def tearDown(self): self.temp.cleanup()

    def document(self, valid, split='train'):
        return dict(schema='eopar.geometry.runtime.v1', state='HUMAN_REVIEWED', split_sha256='split',
                    review_evidence={str(self.mapping): sha(self.mapping)}, records=[dict(
                        image_id=str(i), split=split, width=24, height=64, bands=bands_for(24, 64),
                        source_sha256='0'*64, valid_regions=valid,
                        answers={g:'valid' if g in valid else 'uncertain' for g in REGIONS},
                        reviewer='SYNTHETIC_TEST_ONLY') for i in range(32)])

    def dataset(self, valid, **kwargs):
        path = self.root / 'geometry.json'
        path.write_text(json.dumps(self.document(valid)))
        return InterventionDataset(Images(), self.mapping, size=64, geometry_manifest=path, **kwargs)

    def test_sampling_never_uses_invalid_regions(self):
        ds = self.dataset(['head', 'upper'], two_types=True)
        kinds = set()
        for i in range(32):
            s = ds[i]; kinds.add(s['intervention_type'])
            self.assertIn(s['region'], ['head', 'upper'])
            self.assertIn(s['target_region'], ['head', 'upper'])
            self.assertEqual(s['vis_valid'][2:].sum().item(), 0)
            if s['intervention_type'] == 'outside':
                self.assertNotEqual(s['region'], s['target_region'])
                self.assertEqual(s['rank_weights'].sum().item(), 0)
        self.assertEqual(kinds, {'inside', 'outside'})

    def test_zero_valid_is_classification_only(self):
        ds = self.dataset([], two_types=True)
        for i in range(10):
            s = ds[i]
            self.assertTrue(torch.equal(s['img_clean'], s['img_occ']))
            self.assertEqual(s['intervention_type'], 'none')
            for key in ('vis_valid', 'affected_mask', 'intact_mask', 'rank_weights'):
                self.assertEqual(s[key].sum().item(), 0)

    def test_one_region_unavailable_outside_has_no_supervision(self):
        ds = self.dataset(['shoes'], two_types=True)
        found = False
        for i in range(32):
            s = ds[i]
            self.assertEqual(s['region'], 'shoes')
            if s['outside_requested']:
                found = True
                self.assertEqual(s['intervention_type'], 'none')
                self.assertTrue(torch.equal(s['img_clean'],s['img_occ']))
                for key in ('vis_valid', 'affected_mask', 'intact_mask', 'rank_weights'):
                    self.assertEqual(s[key].sum().item(), 0)
        self.assertTrue(found)

    def test_size_split_and_coordinates_fail_closed(self):
        ds = self.dataset(['head'])
        ds.geometry_records['0']['split'] = 'val'
        with self.assertRaises(ValueError): ds[0]
        doc = self.document(['head']); doc['records'][0]['bands']['head'][3] += 1
        path = self.root / 'bad.json'; path.write_text(json.dumps(doc))
        with self.assertRaises(ValueError): read_geometry(path)
        path.write_text(json.dumps({'schema':'eopar.geometry_review.v1','state':'PROVISIONAL'}))
        with self.assertRaises(ValueError): read_geometry(path)

    def test_union_of_regions_is_insufficient_coverage(self):
        doc = self.document(list(REGIONS))
        with self.assertRaises(ValueError): require_coverage({r['image_id']: r for r in doc['records']})

    def test_source_hash_and_evidence_change_rejected(self):
        image = self.root / 'image.png'; Image.new('RGB', (24, 64)).save(image)
        doc = self.document(['head']); row = doc['records'][0]
        row['image_id'] = 'image.png'; row['source_sha256'] = sha(image); doc['records'] = [row]
        path = self.root / 'runtime.json'; path.write_text(json.dumps(doc))
        names = {'train': {'image.png'}, 'val': set()}
        verify_sources(path, self.root, 'split', names)
        with self.assertRaises(ValueError): verify_sources(path, self.root, 'wrong-split', names)
        with self.assertRaises(ValueError): verify_sources(path, self.root, 'split', {'train': set(), 'val': {'image.png'}})
        Image.new('RGB', (24,64), 'red').save(image)
        with self.assertRaises(ValueError): verify_sources(path, self.root, 'split', names)
        row['source_sha256'] = sha(image); path.write_text(json.dumps(doc)); self.mapping.write_text('{}')
        with self.assertRaises(ValueError): verify_sources(path, self.root, 'split', names)

    def test_agreement_hand_computation(self):
        r = agreement(['valid','valid','invalid','invalid'], ['valid','invalid','valid','invalid'])
        self.assertEqual(r['agreement'], .5); self.assertEqual(r['cohens_kappa'], 0)
        self.assertIsNone(agreement(['valid'], ['valid'])['cohens_kappa'])

    def test_production_objective_excludes_invalid_supervision_gradient(self):
        from eopar.tests.test_verification import criterion, TestProductionObjective
        c, o, b, cfg = TestProductionObjective().fixture()
        for key in ('vis_valid', 'intact_mask', 'affected_mask', 'rank_weights'): b[key].zero_()
        loss, parts = objective(c, o, b, criterion(), cfg)
        loss.backward()
        self.assertGreater(c['attr_logits'].grad.abs().sum().item(), 0)
        for branch in (c, o):
            self.assertEqual(branch['observability_logits'].grad.abs().sum().item(), 0)
        self.assertEqual(o['attr_logits'].grad.abs().sum().item(), 0)
        for key in ('L_vis', 'L_consist', 'L_obs', 'L_rank'): self.assertEqual(parts[key], 0)

    def review_fixture(self):
        images=[]
        for split, n in [('train', 400), ('val', 100)]:
            for i in range(n):
                images.append(dict(image_id=f'{split}/{i}.png', split=split, width=24, height=64,
                                   source_sha256='0'*64, preview_sha256='1'*64, bands=bands_for(24,64)))
        cross=[r['image_id'] for r in images if int(r['image_id'].split('/')[-1][:-4]) % 4 == 0]
        m=self.root/'manifest.json'; m.write_text(json.dumps(dict(images=images,cross_review_ids=cross,pkl_sha256='split')))
        paths=[]
        for who in ('a','b'):
            rows=[{**r, 'reviewer':who, 'reviewed_at':'TEST_ONLY', 'answers':dict.fromkeys(REGIONS,'valid')}
                  for r in images if who=='a' or r['image_id'] in cross]
            doc=dict(schema='eopar.geometry_review.v1',manifest_sha256=sha(m),does_not_authorize_training=True,records=rows)
            path=self.root/f'{who}.json';path.write_text(json.dumps(doc));paths.append(path)
        return m,*paths

    def test_compile_complete_independent_and_conflict(self):
        m,a,b=self.review_fixture()
        result=compile_geometry(m,a,b)
        self.assertEqual(result['coverage']['train']['valid_images_by_region']['head'],400)
        changed=json.loads(b.read_text());changed['records'][0]['answers']['head']='invalid';b.write_text(json.dumps(changed))
        with self.assertRaises(ValueError): compile_geometry(m,a,b)
        d=self.root/'decision.json';d.write_text(json.dumps(dict(records=[dict(image_id=changed['records'][0]['image_id'],
            reviewer='adjudicator',notes='TEST FIXTURE',reviewed_at='TEST_ONLY',answers={'head':'uncertain'})])))
        result=compile_geometry(m,a,b,d)
        self.assertNotIn('head',result['records'][0]['valid_regions'])

    def test_duplicate_same_reviewer_and_partial_rejected(self):
        for mode in ('duplicate','same','partial','tamper'):
            m,a,b=self.review_fixture();doc=json.loads(b.read_text())
            if mode=='duplicate':doc['records'].append(copy.deepcopy(doc['records'][0]))
            if mode=='same':doc['records'][0]['reviewer']='a'
            if mode=='partial':del doc['records'][0]['answers']['head']
            if mode=='tamper':doc['records'][0]['bands']['head'][3]+=1
            b.write_text(json.dumps(doc))
            with self.assertRaises(ValueError):compile_geometry(m,a,b)

    def test_official_clean_evaluation_is_independent_of_occluded_input(self):
        from eopar.train.run import evaluate_clean
        from eopar.verification.toy_process import Model, Data
        from torch.utils.data import DataLoader
        torch.manual_seed(42)
        model=Model()
        data=Data('val')
        torch.manual_seed(7)
        first=evaluate_clean(model,DataLoader(data,batch_size=2),torch.device('cpu'),['a','b'])
        class BadOcclusion(Data):
            def __getitem__(self,i):
                row=super().__getitem__(i);row['img_occ'].fill_(float('nan'));return row
        torch.manual_seed(7)
        second=evaluate_clean(model,DataLoader(BadOcclusion('val'),batch_size=3),torch.device('cpu'),['a','b'])
        self.assertEqual(first,second)
        self.assertEqual(first['samples'],len(data))
        self.assertEqual(first['threshold'],.5)

    def test_pilot_gate_requires_geometry_and_review_hashes(self):
        from unittest.mock import patch
        from eopar.verification.gate import validate_gate, REQUIRED_GPU
        from eopar.train.runtime import ROOT
        m,a,b=self.review_fixture();doc=compile_geometry(m,a,b)
        g=self.root/'compiled.json';g.write_text(json.dumps(doc))
        cfg=self.root/'config.json';cfg.write_text(json.dumps({'geometry_manifest':str(g)}))
        gate=self.root/'gate.json'
        report=dict(state='PASS',authorization='pilot_only',release_root=str(ROOT.resolve()),
                    source_hashes={},environment={},config_hashes={'B1':sha(cfg)},cpu='PASS',data='PASS',
                    gpu_checks={k:'PASS' for k in REQUIRED_GPU},input_hashes={str(g):sha(g),**doc['review_evidence']})
        with patch('eopar.verification.gate.source_hashes',return_value={}),patch('eopar.verification.gate.environment_identity',return_value={}):
            gate.write_text(json.dumps(report));validate_gate(gate,'B1',cfg)
            del report['input_hashes'][str(a)]
            gate.write_text(json.dumps(report))
            with self.assertRaises(ValueError):validate_gate(gate,'B1',cfg)
            cfg.write_text('{}');report['config_hashes']['B1']=sha(cfg);gate.write_text(json.dumps(report))
            with self.assertRaises(ValueError):validate_gate(gate,'B1',cfg)

    def test_accumulated_cohorts_cannot_duplicate_images(self):
        from eopar.operations.compile_geometry import compile_batches
        m,a,b=self.review_fixture()
        batch=dict(manifest=m,primary=a,secondary=b)
        result=compile_batches([batch])
        self.assertEqual(len(result['records']),500)
        self.assertEqual(result['agreement']['head']['n'],125)
        with self.assertRaises(ValueError):compile_batches([batch,batch])


if __name__ == '__main__': unittest.main()
