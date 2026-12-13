"""Single-GPU matched training, bounded smoke/pilot, resume and locked evaluation."""
import argparse
import json
import math
import os
import pickle
import random
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from aq_visibility.workflow.protocol import resolve, sha, dump, source_hashes, VERSION
from aq_visibility.workflow.evidence import SCHEMA
from aq_visibility.workflow.transforms import StudyTransform
from aq_visibility.dataset.clip_dataset import PARDataset
from aq_visibility.dataset.occlusion_dataset import OcclusionPairDataset, collate_occlusion_batch
from aq_visibility.losses.climpar_loss import CLIMPPARLoss
from aq_visibility.metrics.metrics_aq import (compute_metrics, per_attr_ma_dict, visibility_metrics,
    consistency_gap, per_region_attr_metrics)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda']: torch.cuda.set_rng_state_all(state['cuda'])


def dataset(cfg, split, pair_root=None, training=False):
    transform = StudyTransform(training, cfg.img_height, cfg.img_width, cfg.use_occ_aug)
    kwargs = dict(pkl_path=cfg.pkl_path,img_dir=cfg.img_dir,split=split,transform=transform)
    if pair_root:
        path=Path(pair_root)/f'occlusion_pairs_{split}.pkl'
        with path.open('rb') as f: manifest=pickle.load(f)
        if manifest.get('schema') != SCHEMA or manifest.get('split_sha256') != sha(cfg.pkl_path):
            raise ValueError('Reviewed pair schema/split mismatch')
        if cfg.use_visibility:
            records=list(manifest['by_imgname'].values())
            if sum(sum(r['vis_valid']) for r in records)==0:
                raise ValueError(f'No valid visibility labels for {split}; obtain human evidence review first')
            if cfg.lambda_c and sum(sum(r['consist_mask']) for r in records)==0:
                raise ValueError(f'No intact evidence labels for {split}')
        return OcclusionPairDataset(**kwargs,occlusion_pkl_path=str(path),occ_img_dir=str(Path(pair_root)/'occlusion_images'))
    if cfg.use_visibility and training:
        raise ValueError('Visibility training requires reviewed pairs')
    ds=PARDataset(**kwargs)
    ds.partition=split
    return ds


def unpack(batch, device):
    if isinstance(batch,dict):
        return {k:v.to(device) if torch.is_tensor(v) else v for k,v in batch.items()}
    images, labels, names, domain=batch
    return dict(img_clean=images.to(device),labels=labels.to(device),imgname=list(names),domain_token=domain.to(device))


def objective(model, batch, criterion, attrs, cfg):
    logits, features = model(batch['img_clean'],batch['domain_token'],attrs)
    occ = None
    if cfg.use_visibility or cfg.lambda_c > 0:
        occ, occ_features = model(batch['img_occ'],batch['domain_token'],attrs)
        features = dict(features)
        features['vis_pred'] = occ_features['vis_pred']
    loss, parts = criterion(logits,batch['labels'],features,
        vis_target=batch.get('vis_target'),vis_valid_mask=batch.get('vis_valid'),
        logits_occ=occ,consist_mask=batch.get('consist_mask'))
    return loss, parts


def accumulation_divisor(index, batches, accumulation):
    return min(accumulation, batches - (index//accumulation)*accumulation)


def train_epoch(model, loader, criterion, optimizer, scheduler, scaler, cfg, max_batches=0, check_gradients=False):
    model.train(); optimizer.zero_grad(set_to_none=True)
    n = min(len(loader),max_batches) if max_batches else len(loader)
    if n == 0: raise ValueError('Empty train loader')
    totals={}; grad_report={}
    for i, raw in enumerate(loader):
        if i >= n: break
        batch=unpack(raw,cfg.device)
        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            loss, parts=objective(model,batch,criterion,loader.dataset.attributes,cfg)
        if not torch.isfinite(loss): raise FloatingPointError('Non-finite objective')
        scaler.scale(loss / accumulation_divisor(i,n,cfg.grad_accum_steps)).backward()
        if check_gradients and i == 0:
            for name,p in model.named_parameters():
                if not p.requires_grad and p.grad is not None:
                    raise AssertionError(f'Frozen parameter has gradient: {name}')
            for module in ('query_decoder','query_heads.attr_head','query_heads.vis_head','ms_tokenizer','mlp_head'):
                ps=[p for name,p in model.named_parameters() if name.startswith(module+'.') and p.requires_grad]
                if ps and (module!='query_heads.vis_head' or bool(batch.get('vis_valid',torch.zeros(1)).sum()>0)):
                    present=[p.grad for p in ps if p.grad is not None]
                    grad_report[module]=bool(present and all(torch.isfinite(g).all() for g in present)
                                             and any(g.abs().sum()>0 for g in present))
            if not all(grad_report.values()):
                raise AssertionError(f'Missing/nonfinite active head gradients: {grad_report}')
        for key,value in parts.items():
            if key!='_total': totals[key]=totals.get(key,0.)+float(value.detach())
        if (i+1)%cfg.grad_accum_steps==0 or i+1==n:
            before=scaler.get_scale(); scaler.step(optimizer); scaler.update()
            if scaler.get_scale() >= before: scheduler.step()
            optimizer.zero_grad(set_to_none=True)
        if i%cfg.log_interval==0: print(json.dumps(dict(batch=i+1,loss=float(loss.detach()))),flush=True)
    return dict(losses={k:v if k.endswith('_count') else v/n for k,v in totals.items()},
                batches=n,gradient_check=grad_report)


@torch.no_grad()
def evaluate(model,loader,cfg,region_map,output,max_batches=0):
    model.eval(); arrays={}; names=[]; severities=[]
    if str(cfg.device).startswith('cuda'): torch.cuda.synchronize()
    started=time.monotonic()
    for i,raw in enumerate(loader):
        if max_batches and i>=max_batches: break
        b=unpack(raw,cfg.device)
        with torch.amp.autocast('cuda',enabled=cfg.use_amp):
            z,features=model(b['img_clean'],b['domain_token'],loader.dataset.attributes)
            occ_features={}
            if 'img_occ' in b:
                oz,occ_features=model(b['img_occ'],b['domain_token'],loader.dataset.attributes)
        values=dict(probabilities=z.float().sigmoid(),labels=b['labels'])
        if 'img_occ' in b:
            values.update(occluded_probabilities=oz.float().sigmoid(),paired=b['paired'],
                vis_target=b['vis_target'],vis_valid=b['vis_valid'],consist_mask=b['consist_mask'])
            severities.extend(b['severity'])
        if 'vis_pred' in features: values['clean_visibility']=features['vis_pred'].float()
        if 'vis_pred' in occ_features: values['occluded_visibility']=occ_features['vis_pred'].float()
        for k,v in values.items(): arrays.setdefault(k,[]).append(v.cpu().numpy())
        names.extend(b['imgname'])
    if str(cfg.device).startswith('cuda'): torch.cuda.synchronize()
    elapsed=time.monotonic()-started
    a={k:np.concatenate(v) for k,v in arrays.items()}
    if not a: raise ValueError('Empty evaluation')
    attrs=loader.dataset.attributes
    p,y=a['probabilities'],a['labels']
    result=dict(clean=compute_metrics(p,y),per_attr_mA=per_attr_ma_dict(p,y,attrs),
        per_attr_support={name:dict(positive=int(y[:,j].sum()),negative=int((1-y[:,j]).sum()),
            recall=float(((p[:,j]>.5)&(y[:,j]==1)).sum()/y[:,j].sum()) if y[:,j].sum() else None)
            for j,name in enumerate(attrs)},
        regions={r:per_region_attr_metrics(p,y,attrs,region_map,r) for r in ('head','upper','lower','shoes')})
    if 'paired' in a:
        paired=a['paired'].astype(bool); op=a['occluded_probabilities']
        result['occluded']=compute_metrics(op[paired],y[paired])
        result['occluded_regions']={r:per_region_attr_metrics(op[paired],y[paired],attrs,region_map,r)
                                    for r in ('head','upper','lower','shoes')}
        result['by_severity']={s:compute_metrics(op[paired & (np.array(severities)==s)],y[paired & (np.array(severities)==s)])
                               for s in ('light','medium','heavy')}
        result.update(consistency_gap(p[paired],op[paired],a['consist_mask'][paired]))
        if 'occluded_visibility' in a:
            result['visibility_proxy']=visibility_metrics(a['occluded_visibility'],a['vis_target'],a['vis_valid'])
    result.update(evaluation_seconds=elapsed,images_per_second=len(names)/max(elapsed,1e-9),protocol=VERSION,threshold=.5,comparison='strict_greater',split=loader.dataset.partition)
    output=Path(output); output.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output.with_suffix('.npz'),**a,names=np.array(names),attributes=np.array(attrs),severities=np.array(severities))
    dump(output.with_suffix('.json'),result)
    print(json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
    return result


def save_checkpoint(path,model,optimizer,scheduler,scaler,epoch,best,identity,generator):
    temp=path.with_suffix('.tmp')
    torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
        scaler=scaler.state_dict(),epoch=epoch,best_mA=best,identity=identity,rng=rng_state(),
        loader_rng=generator.get_state()),temp)
    os.replace(temp,path)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--variant',required=True); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pkl',required=True); p.add_argument('--images',required=True)
    p.add_argument('--pairs'); p.add_argument('--audit',required=True); p.add_argument('--output',required=True)
    p.add_argument('--vision-weights',required=True); p.add_argument('--pretrained-lock',required=True)
    p.add_argument('--region-map',default='data/occlusion/body_region_map.json')
    p.add_argument('--mode',choices=('smoke','pilot','train','eval'),default='pilot')
    p.add_argument('--split',choices=('val','test'),default='val')
    p.add_argument('--checkpoint'); p.add_argument('--resume',action='store_true')
    p.add_argument('--microbatch',type=int,default=8); p.add_argument('--workers',type=int,default=4)
    p.add_argument('--smoke-batches',type=int,default=4)
    p.add_argument('--smoke-val-batches',type=int,default=2)
    p.add_argument('--lambda-c',type=float); p.add_argument('--background-weights')
    p.add_argument('--ablation-evidence',help='Validation-only decision JSON for MS/background')
    a=p.parse_args()
    if a.smoke_batches<1 or a.smoke_val_batches<1: p.error('Smoke batch limits must be positive')
    cfg=resolve(a.variant,a.seed,pkl_path=str(Path(a.pkl).resolve()),img_dir=str(Path(a.images).resolve()),
        output_dir=str(Path(a.output).resolve()),vmamba_pretrained_path=str(Path(a.vision_weights).resolve()),
        num_workers=a.workers)
    cfg.body_region_map_path=str(Path(a.region_map).resolve())
    if a.pairs:
        cfg.occlusion_pkl_path=str((Path(a.pairs)/'occlusion_pairs_train.pkl').resolve())
        cfg.occlusion_img_dir=str((Path(a.pairs)/'occlusion_images').resolve())
    if a.microbatch<1 or 64%a.microbatch: p.error('--microbatch must divide 64')
    cfg.batch_size=a.microbatch; cfg.grad_accum_steps=64//a.microbatch
    if a.lambda_c is not None:
        if cfg.lambda_c==0 or a.lambda_c not in (.05,.1,.2): p.error('Sensitivity only for consistency variants: .05/.1/.2')
        cfg.lambda_c=a.lambda_c
    if cfg.use_multiscale or a.background_weights:
        if not a.ablation_evidence: p.error('MS/background require validation-only ablation evidence')
        evidence=json.loads(Path(a.ablation_evidence).read_text())
        if evidence.get('split')!='val' or not evidence.get('approved') or not evidence.get('report_sha256'):
            p.error('Ablation evidence must record reviewed validation report hash and decision')
        reports=evidence.get('reports',{})
        if evidence.get('report_path'): reports[evidence['report_path']]=evidence['report_sha256']
        if not reports or any(sha(path)!=expected for path,expected in reports.items()):
            p.error('Ablation evidence must bind existing unchanged validation reports')
        if cfg.variant_id in ('C4b_MS','C4-L1_MS') and evidence.get('kind')!='multiscale_extension':
            p.error('Consistency + MS requires the matched three-seed C3/C3_MS extension decision')
    if a.background_weights:
        if not cfg.use_attr_queries: p.error('Background ablation requires AQ')
        cfg.use_background=True; cfg.background_ckpt=a.background_weights
    audit=json.loads(Path(a.audit).read_text())
    if not audit.get('passed') or audit.get('split_sha256')!=sha(a.pkl) or audit.get('images_root')!=str(Path(a.images).resolve()):
        raise ValueError('A passing audit for these exact inputs is required')
    out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'
    if not torch.cuda.is_available(): raise RuntimeError('Real VMamba/Mamba execution requires CUDA')
    seed_all(cfg.seed)
    lock=json.loads(Path(a.pretrained_lock).read_text())
    for name,expected in lock.items():
        if sha(name)!=expected: raise ValueError(f'Pretrained hash mismatch: {name}')
    from aq_visibility.workflow.model import build_model
    model=build_model(cfg)
    if not set(model.pretrained_files.values()).issubset(set(lock.values())):
        raise ValueError('Loaded pretrained files not covered by lock')
    model=model.to(cfg.device)
    identity=dict(protocol=VERSION,config=asdict(cfg),split_sha256=sha(a.pkl),audit_sha256=sha(a.audit),
        environment=dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name()),
        source=source_hashes(Path(__file__).resolve().parents[2]),pretrained=model.pretrained_files,
        region_map_sha256=sha(a.region_map),pairs={})
    if a.pairs:
        if sha(Path(a.pairs)/'body_region_map.json')!=sha(a.region_map):
            # Compare decoded maps to permit harmless JSON formatting differences.
            if json.loads((Path(a.pairs)/'body_region_map.json').read_text())!=json.loads(Path(a.region_map).read_text()):
                raise ValueError('Pair/evaluation region maps differ')
        for split in ('train','val','test'):
            path=Path(a.pairs)/f'occlusion_pairs_{split}.pkl'
            identity['pairs'][split]=sha(path)
            with path.open('rb') as f: manifest=pickle.load(f)
            if manifest.get('schema')!=SCHEMA: raise ValueError('Unreviewed pairs are not training supervision')
            for name,r in manifest['by_imgname'].items():
                for path,expected in ((Path(a.images)/name,r['source_sha256']),
                    (Path(a.pairs)/'occlusion_images'/r['occ_rel_path'],r['occ_sha256']),
                    (Path(a.pairs)/'occlusion_images'/r['mask_rel_path'],r['mask_sha256'])):
                    if sha(path)!=expected: raise ValueError(f'Pair source changed: {path}')
    if a.mode=='eval':
        if not a.checkpoint: p.error('--checkpoint required for eval')
        ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
        # Evaluation may write to a new folder but must use the trained architecture/config.
        expected=dict(ckpt['identity']['config']); actual=asdict(cfg)
        for field in ('output_dir','num_workers'): expected.pop(field,None); actual.pop(field,None)
        if expected!=actual or ckpt['identity']['source']!=identity['source']:
            raise ValueError('Evaluation configuration/source differs from checkpoint')
        if ckpt['identity']['split_sha256']!=identity['split_sha256'] or ckpt['identity']['pretrained']!=identity['pretrained']:
            raise ValueError('Evaluation split/pretrained identity mismatch')
        model.load_state_dict(ckpt['model'])
        ds=dataset(cfg,a.split,a.pairs)
        loader=DataLoader(ds,batch_size=cfg.batch_size,num_workers=a.workers,
                          collate_fn=collate_occlusion_batch if a.pairs else None)
        evaluate(model,loader,cfg,json.loads(Path(a.region_map).read_text()),out/f'{a.split}_metrics')
        return
    identity['diagnostic_smoke']=a.mode=='smoke'
    if a.mode=='smoke': identity['smoke_limits']=[a.smoke_batches,a.smoke_val_batches]
    if (out/'manifest.json').exists():
        if json.loads((out/'manifest.json').read_text())!=identity: raise ValueError('Run identity changed; use fresh output')
        if not a.resume: raise ValueError('Output exists: use --resume or fresh output')
    dump(out/'manifest.json',identity); print(json.dumps(asdict(cfg),indent=2),flush=True)
    train=dataset(cfg,'train',a.pairs if cfg.use_visibility else None,True)
    val=dataset(cfg,'val',a.pairs)
    if len(train.attributes)!=57: raise ValueError('Study requires 57 attributes')
    generator=torch.Generator().manual_seed(cfg.seed)
    loader=DataLoader(train,batch_size=cfg.batch_size,shuffle=True,num_workers=a.workers,drop_last=False,
        generator=generator,collate_fn=collate_occlusion_batch if cfg.use_visibility else None)
    vloader=DataLoader(val,batch_size=cfg.batch_size,num_workers=a.workers,
        collate_fn=collate_occlusion_batch if a.pairs else None)
    criterion=CLIMPPARLoss(config=cfg).to(cfg.device)
    optimizer=torch.optim.AdamW([v for v in model.parameters() if v.requires_grad],lr=cfg.lr,weight_decay=cfg.weight_decay)
    steps=math.ceil(len(loader)/cfg.grad_accum_steps)
    def schedule(step):
        warm=cfg.warmup_epochs*steps
        if step<warm: return (step+1)/max(1,warm)
        return .5*(1+math.cos(math.pi*min(1,(step-warm)/max(1,(cfg.epochs-cfg.warmup_epochs)*steps))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,schedule)
    scaler=torch.amp.GradScaler('cuda',enabled=cfg.use_amp)
    start,best=0,float('-inf')
    if a.resume:
        ckpt=torch.load(out/'latest.pth',map_location='cpu',weights_only=False)
        if ckpt['identity']!=identity: raise ValueError('Resume identity mismatch')
        model.load_state_dict(ckpt['model']); optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler']); scaler.load_state_dict(ckpt['scaler'])
        start,best=ckpt['epoch'],ckpt['best_mA']; restore_rng(ckpt['rng']); generator.set_state(ckpt['loader_rng'])
    end={'smoke':1,'pilot':5,'train':30}[a.mode]
    region_map=json.loads(Path(a.region_map).read_text())
    for epoch in range(start,end):
        t=time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        dump(out/'status.json',dict(state='RUNNING',mode=a.mode,epoch=epoch+1,pid=os.getpid()))
        stats=train_epoch(model,loader,criterion,optimizer,scheduler,scaler,cfg,a.smoke_batches if a.mode=='smoke' else 0,a.mode=='smoke')
        metrics=evaluate(model,vloader,cfg,region_map,out/f'val_epoch_{epoch+1:02d}',a.smoke_val_batches if a.mode=='smoke' else 0)
        ma=metrics['clean']['mA']
        if ma is None: raise ValueError('Validation mA unavailable')
        improved=ma>best; best=max(best,ma)
        save_checkpoint(out/'latest.pth',model,optimizer,scheduler,scaler,epoch+1,best,identity,generator)
        if improved: save_checkpoint(out/'best.pth',model,optimizer,scheduler,scaler,epoch+1,best,identity,generator)
        dump(out/f'epoch_{epoch+1:02d}.json',dict(epoch=epoch+1,seconds=time.monotonic()-t,train=stats,metrics=metrics,
            peak_vram_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        # Operational stop request is checked only AFTER durable epoch checkpoint.
        if (out/'STOP_AFTER_EPOCH').exists(): break
    dump(out/'status.json',dict(mode=a.mode,completed_epoch=epoch+1 if start<end else start,
        full_training_complete=a.mode=='train' and (epoch+1 if start<end else start)==30))

if __name__=='__main__': main()
