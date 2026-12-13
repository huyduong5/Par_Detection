import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from experiments.par_quality_eval.evaluate import validation_records,ValDataset,completed_checkpoint,require_clean_parity
from experiments.par_quality_train.run import specification
from eopar.train.runtime import digest
from eopar.eval.metrics import par_metrics
from eopar.eval.artifacts import save_predictions

class EvaluationTests(unittest.TestCase):
 def setUp(self):self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name);(self.root/'manifests').mkdir()
 def tearDown(self):self.temp.cleanup()
 def manifest(self):
  rows=[]
  for i in range(3):
   row=dict(image_id=f'{i}.jpg',width=11,height=17,labels=[i%2,1-i%2],versions={})
   for scale in (1,2,4,8):
    path=self.root/f'{i}_{scale}.png';Image.new('RGB',(11,17),(i*50,100,150)).save(path)
    row['versions'][str(scale)]=dict(path=path.name,sha256=digest(path))
   rows.append(row)
  f=self.root/'manifests/val.jsonl';f.write_text('\n'.join(json.dumps(r) for r in rows))
  protocol=self.root/'protocol.json';protocol.write_text('{}')
  index=self.root/'manifests/index.json';index.write_text(json.dumps(dict(state='complete',attributes=['a','b'],protocol_sha256=digest(protocol),splits={'val':dict(path='manifests/val.jsonl',sha256=digest(f))})))
  return index,rows
 def test_no_test_manifest_required(self):
  m,rows=self.manifest();root,index,actual,_=validation_records(m);self.assertEqual(actual,rows)
  for scale in (1,2,4,8):
   ds=ValDataset(m,scale);self.assertEqual(len(ds),3);self.assertEqual(ds[0]['image'].shape,(3,448,448));self.assertEqual(ds[1]['labels'].tolist(),[1,0])
 def test_corrupt_or_escaping_image_rejected(self):
  m,rows=self.manifest();ds=ValDataset(m,2);(self.root/rows[0]['versions']['2']['path']).write_bytes(b'broken')
  with self.assertRaises(ValueError):ds[0]
  ds.rows[0]['versions']['2']['path']='../outside.png'
  with self.assertRaises(ValueError):ds[0]
 def test_manifest_mutation_and_duplicate_ids_rejected(self):
  m,rows=self.manifest();f=self.root/'manifests/val.jsonl';f.write_text('{}')
  with self.assertRaises(ValueError):validation_records(m)
  rows=[rows[0],rows[0]];f.write_text('\n'.join(json.dumps(r) for r in rows));idx=json.loads(m.read_text());idx['splits']['val']['sha256']=digest(f);m.write_text(json.dumps(idx))
  with self.assertRaises(ValueError):validation_records(m)
 def test_moving_checkpoint_rejected_and_selected_score_bound(self):
  pilot=self.root/'pilot';pilot.mkdir();status=pilot/'status.json';status.write_text(json.dumps(dict(state='RUNNING',completed_epochs=4,not_eopar=True)))
  with self.assertRaises(ValueError):completed_checkpoint(pilot,'clean')
  status.write_text(json.dumps(dict(state='PILOT_COMPLETE',completed_epochs=5,not_eopar=True)))
  state=dict(epoch=4,best=.7,attributes=['a','b'],evidence=dict(spec=specification('clean'),source_hashes={'fixture':'only'},environment={}))
  torch.save(state,pilot/'best.pth');(pilot/'epoch04.json').write_text(json.dumps(dict(validation=dict(samples=3,metrics={'par':{'mA':.7}}))))
  with patch('experiments.par_quality_eval.evaluate.training_identity',return_value={'fixture':'only'}),patch('experiments.par_quality_eval.evaluate.environment_identity',return_value={}):
   self.assertEqual(completed_checkpoint(pilot,'clean')[2]['epoch'],4)
   with self.assertRaises(ValueError):completed_checkpoint(pilot,'mixed')
   state['best']=.8;torch.save(state,pilot/'best.pth')
   with self.assertRaises(ValueError):completed_checkpoint(pilot,'clean')
 def test_clean_parity_and_prediction_roundtrip(self):
  p=np.array([[.9,.1],[.1,.9],[.9,.9]]);y=np.array([[1,0],[0,1],[1,0]])
  metrics=par_metrics(p,y);reference=dict(samples=3,metrics={'par':metrics});result=dict(samples=3,par=metrics)
  require_clean_parity(result,reference)
  with self.assertRaises(ValueError):require_clean_parity(dict(result,samples=2),reference)
  wrong=dict(metrics,mA=metrics['mA']+.01)
  with self.assertRaises(ValueError):require_clean_parity(dict(result,par=wrong),reference)
  path=self.root/'predictions.npz';save_predictions(path,dict(clean=p,labels=y,names=np.array(['a','b','c']),attributes=np.array(['x','y'])))
  with np.load(path,allow_pickle=False) as data:self.assertEqual(par_metrics(data['clean'],data['labels']),metrics)

 def test_paired_predictions_reject_decision_changes_even_if_metrics_cancel(self):
  from experiments.par_quality_eval.evaluate import require_paired_predictions
  a=np.array([[.4999,.5001],[.5001,.4999]])
  require_paired_predictions(a,a.copy())
  # Same aggregate metric, opposite per-image predictions: must fail.
  with self.assertRaises(ValueError):require_paired_predictions(a,a[::-1])
  with self.assertRaises(ValueError):require_paired_predictions(np.array([[.9]]),np.array([[.91]]))
