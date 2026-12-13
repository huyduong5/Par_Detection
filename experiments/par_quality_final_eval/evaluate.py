import argparse,hashlib,io,json,pickle,time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from eopar.datasets.interventions import encode
from eopar.eval.artifacts import save_predictions
from eopar.eval.metrics import evaluate_arrays,par_metrics
from eopar.train.run import load_config
from eopar.train.runtime import ROOT,digest,environment_identity,write_json
from experiments.par_quality_train.run import identity as training_identity,model_and_loss,specification


def identity():
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted((ROOT/'experiments/par_quality_final_eval').rglob('*.py'))}


def validation_records(manifest):
    manifest=Path(manifest);index=json.loads(manifest.read_text());root=manifest.parent.parent
    if index.get('state')!='complete' or digest(root/'protocol.json')!=index['protocol_sha256']:raise ValueError('Incomplete/changed benchmark protocol')
    # Deliberately never open test.jsonl: no test evaluation or checkpoint selection here.
    file=root/index['splits']['val']['path']
    if not file.resolve().is_relative_to(root.resolve()) or digest(file)!=index['splits']['val']['sha256']:raise ValueError('Validation manifest changed')
    rows=[json.loads(line) for line in file.read_text().splitlines()]
    names=[r['image_id'] for r in rows]
    if not names or len(names)!=len(set(names)):raise ValueError('Empty/duplicate validation IDs')
    attrs=index['attributes']
    if len(attrs)!=len(set(attrs)):raise ValueError('Duplicate attributes')
    for row in rows:
        y=np.asarray(row['labels'])
        if y.shape!=(len(attrs),) or not np.isin(y,[0,1]).all():raise ValueError('Invalid validation labels')
    return root,index,rows,json.loads((root/'protocol.json').read_text())


class ValDataset(Dataset):
    def __init__(self,manifest,scale):
        if scale not in (1,2,4,8):raise ValueError('Invalid resolution scale')
        self.root,self.index,self.rows,_=validation_records(manifest);self.scale=scale;self.attributes=self.index['attributes']
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];v=r['versions'][str(self.scale)];p=self.root/v['path']
        if not p.resolve().is_relative_to(self.root.resolve()):raise ValueError('Unsafe image path')
        raw=p.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=v['sha256']:raise ValueError('Degradation PNG changed')
        with Image.open(io.BytesIO(raw)) as im:
            if im.format!='PNG' or im.size!=(r['width'],r['height']):raise ValueError('Invalid PNG geometry')
            x=encode(im.convert('RGB'),448)
        return dict(image=x,labels=torch.tensor(r['labels'],dtype=torch.float32),name=r['image_id'],domain=torch.zeros(32,768))


def completed_checkpoint(pilot,mode):
    pilot=Path(pilot);status=json.loads((pilot/'status.json').read_text())
    if status.get('state')!='TRAIN_COMPLETE' or status.get('completed_epochs')!=30 or status.get('not_eopar') is not True:raise ValueError('30 epoch training not complete')
    path=pilot/'best.pth';sha=digest(path);state=torch.load(path,map_location='cpu',weights_only=False)
    proof=state['recovery'];manifest=json.loads((pilot/'manifest.json').read_text())['proof']
    if proof!=manifest or proof['mode']!=mode or proof['end_epoch']!=30 or proof['model_source_hashes']!=training_identity() or proof['environment']!=environment_identity():raise ValueError('Recovery provenance mismatch')
    if state.get('diagnostic_only') or not 1<=state['epoch']<=30:raise ValueError('Invalid checkpoint')
    c=load_config(ROOT/'eopar/configs/B0.json')
    if proof['split_sha256']!=digest(c['pkl_path']):raise ValueError('Changed split')
    reference=json.loads((pilot/f"epoch{state['epoch']:02d}.json").read_text())['validation']
    if abs(reference['metrics']['par']['mA']-state['best'])>1e-12:raise ValueError('Best score mismatch')
    for name,value in state['model'].items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():raise ValueError('Nonfinite checkpoint '+name)
    return path,sha,state,reference


def load_model(pilot,mode,out):
    path,sha,state,reference=completed_checkpoint(pilot,mode)
    c=load_config(ROOT/'eopar/configs/B0.json')
    model,_=model_and_loss(c,out);model.load_state_dict(state['model'],strict=True);model.eval()
    return model,c,path,sha,state['attributes'],state['epoch'],reference


def require_clean_parity(result,reference):
    if result['samples']!=reference['samples']:raise ValueError('Clean validation sample count differs')
    for key in ('mA','instance_accuracy','instance_f1_mean'):
        if abs(result['par'][key]-reference['metrics']['par'][key])>1e-6:raise ValueError('Clean checkpoint/evaluator parity failed: '+key)



def require_paired_predictions(reference,candidate):
    if reference.shape!=candidate.shape or not np.isfinite(reference).all() or not np.isfinite(candidate).all():raise ValueError('Invalid paired predictions')
    error=float(np.max(np.abs(reference-candidate)))
    if error>.002:raise ValueError('FP16 paired probability tolerance exceeded')
    if not np.array_equal(reference>.5,candidate>.5):raise ValueError('Paired classification decisions differ')
    return dict(max_probability_error=error,probability_tolerance=.002,binary_decisions_equal=True)


def replay_production(model,c,device):
    # Execute the unchanged validator used by the pilot, in this CUDA context.
    from experiments.par_quality_train.run import datasets,validate
    _,dataset=datasets('clean',c)
    probabilities=[]
    def capture(module,args,out):probabilities.append(out['attr_logits'].detach().float().sigmoid().cpu().numpy())
    handle=model.register_forward_hook(capture)
    try:result=validate(model,DataLoader(dataset,batch_size=16,num_workers=4,pin_memory=True),device)
    finally:handle.remove()
    return result,np.concatenate(probabilities),[str(name) for name in dataset.base.img_ids]


def run(pilot,mode,manifest,output,cpu_report):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    cpu=json.loads(Path(cpu_report).read_text())
    if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Missing/stale evaluation CPU preflight')
    root,index,rows,protocol=validation_records(manifest)
    model,c,checkpoint,checkpoint_sha,attrs,epoch,reference=load_model(pilot,mode,output/'model')
    if attrs!=index['attributes'] or digest(c['pkl_path'])!=protocol['split_sha256']:raise ValueError('Attribute order/split mismatch')
    # Bind every validation ID and label to the actual official pickle.
    with open(c['pkl_path'],'rb') as f:data=pickle.load(f)
    indices=data.partition['val'];indices=indices[0] if isinstance(indices,list) else indices
    expected={str(data.image_name[i]):np.asarray(data.label[i]).tolist() for i in np.asarray(indices).ravel()}
    if len(rows)!=len(expected) or any(expected.get(r['image_id'])!=r['labels'] for r in rows):raise ValueError('Validation manifest differs from official labels')
    for r in rows[:128]:
        if digest(r['source_path'])!=r['source_sha256']:raise ValueError('Original image changed')
        with Image.open(r['source_path']) as im:original=encode(im.convert('RGB'),448)
        with Image.open(root/r['versions']['1']['path']) as im:clean=encode(im.convert('RGB'),448)
        if not torch.equal(original,clean):raise ValueError('Clean preprocessing parity failed')
    model.cuda()
    if (output/'val_clean.json').exists():
        replay=json.loads((output/'canonical_replay.json').read_text())
        if digest(output/'canonical_production.npz')!=replay['canonical_predictions_sha256']:raise ValueError('Canonical reference artifact changed')
        with np.load(output/'canonical_production.npz',allow_pickle=False) as saved:
            canonical_probability=saved['clean'].copy();canonical_names=saved['names'].tolist()
        canonical=dict(samples=replay['samples'],metrics={'par':replay['current_production_metrics']});historical=replay['historical_delta']
    else:
        canonical,canonical_probability,canonical_names=replay_production(model,c,torch.device('cuda'))
        historical={key:canonical['metrics']['par'][key]-reference['metrics']['par'][key] for key in ('mA','instance_accuracy','instance_f1_mean')}
        save_predictions(output/'canonical_production.npz',dict(clean=canonical_probability,labels=np.asarray([expected[name] for name in canonical_names]),names=np.asarray(canonical_names),attributes=np.asarray(attrs)))
        write_json(output/'canonical_replay.json',dict(samples=canonical['samples'],current_production_metrics=canonical['metrics']['par'],historical_training_metrics=reference['metrics']['par'],historical_delta=historical,canonical_predictions_sha256=digest(output/'canonical_production.npz'),note='Historical FP16 metric is immutable context-specific evidence. Numerical parity uses unchanged production evaluator replay in this same context, identical decisions required; metric tolerance remains 1e-6.'))
    versions={n:p._version for n,p in model.named_parameters()};results={}
    evidence=dict(mode=mode,kind='classification_control_not_eopar',checkpoint_sha256=checkpoint_sha,
                  selected_epoch=epoch,manifest_sha256=digest(manifest),eval_source_hashes=identity(),
                  training_source_hashes=training_identity(),environment=environment_identity(),split='val',threshold=.5,
                  selection='best clean validation mA from completed 30-epoch training; no test access')
    if (output/'manifest.json').exists() and json.loads((output/'manifest.json').read_text())!=evidence:raise ValueError('Existing output belongs to another evaluation')
    write_json(output/'manifest.json',evidence)
    for scale in (1,2,4,8):
        tag='clean' if scale==1 else f'x{scale}';marker=output/f'val_{tag}.json';npz=output/f'val_{tag}.npz'
        if marker.exists():
            result=json.loads(marker.read_text())
            if result['evidence']!=evidence or digest(npz)!=result['predictions_sha256']:raise ValueError('Stale evaluation artifact')
            with np.load(npz,allow_pickle=False) as a:
                if par_metrics(a['clean'],a['labels'])!=result['par']:raise ValueError('Stored metrics mismatch')
            results[tag]=result;continue
        if npz.exists():raise FileExistsError('Orphan predictions require inspection')
        ds=ValDataset(manifest,scale);loader=DataLoader(ds,batch_size=16,num_workers=2,shuffle=False,pin_memory=True)
        pred=[];labels=[];names=[];start=time.monotonic()
        with torch.no_grad():
            for batch in loader:
                with torch.amp.autocast('cuda'):
                    out=model(batch['image'].cuda(non_blocking=True),batch['domain'].cuda(non_blocking=True),attrs)
                pred.append(out['attr_logits'].float().sigmoid().cpu().numpy());labels.append(batch['labels'].numpy());names.extend(batch['name'])
        if names!=[r['image_id'] for r in rows]:raise ValueError('Evaluation sample order differs')
        arrays=dict(clean=np.concatenate(pred),labels=np.concatenate(labels),names=np.asarray(names),attributes=np.asarray(attrs))
        result=dict(evaluate_arrays(arrays['clean'],arrays['labels']),samples=len(names),scale=scale,evidence=evidence,seconds=time.monotonic()-start)
        if scale==1:
            if names!=canonical_names:raise ValueError('Canonical sample order differs')
            paired=require_paired_predictions(canonical_probability,arrays['clean'])
            require_clean_parity(result,canonical)
            result['clean_parity']=dict(paired,metric_tolerance=1e-6,historical_delta=historical)
        save_predictions(npz,arrays);result['predictions_sha256']=digest(npz);write_json(marker,result);results[tag]=result
        print(mode,tag,'mA',result['par']['mA'],'samples',len(names),flush=True)
    if digest(checkpoint)!=checkpoint_sha or any(p._version!=versions[n] for n,p in model.named_parameters()) or evidence['eval_source_hashes']!=identity() or evidence['training_source_hashes']!=training_identity():raise ValueError('Checkpoint/model/source changed during inference')
    lines=['# Validation resolution — classification control', '', f'Mode: {mode}; selected epoch: {epoch}; 30-epoch training, seed 42. No test evaluation.', '', '| Scale | mA (%) | Mean-instance F1 (%) | Samples |','|---|---:|---:|---:|']
    for tag,r in results.items():lines.append(f"| {tag} | {100*r['par']['mA']:.3f} | {100*r['par']['instance_f1_mean']:.3f} | {r['samples']} |")
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')
    write_json(output/'complete.json',dict(state='COMPLETE',evidence=evidence,results={tag:digest(output/f'val_{tag}.json') for tag in results}))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--mode',choices=['clean','mixed'],required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',required=True);p.add_argument('--cpu-report',required=True);a=p.parse_args()
    try:run(a.pilot,a.mode,a.manifest,a.output,a.cpu_report)
    except Exception as e:
        out=Path(a.output);out.mkdir(parents=True,exist_ok=True);write_json(out/'failure.json',dict(state='FAILED',error=repr(e)));raise
