"""Real reviewed-pair GPU diagnostic; not a scientific training run."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--inputs',required=True)
    p.add_argument('--pairs',required=True);p.add_argument('--output',required=True);p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    def status(**values):
        tmp=out/'status.tmp';tmp.write_text(json.dumps(values,indent=2));tmp.replace(out/'status.json')
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
    lock=open(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock','a')
    for _ in range(1440):
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            status(state='WAIT_GPU_LOCK',gpu=a.gpu,pid=os.getpid());time.sleep(60);continue
        free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        if free>=6500:break
        fcntl.flock(lock,fcntl.LOCK_UN);status(state='WAIT_MEMORY',free_mib=free);time.sleep(60)
    else:raise RuntimeError('GPU wait exceeded 24 hours')
    sys.path.insert(0,a.root)
    import torch
    from aq_visibility.workflow.protocol import resolve,dump,sha
    from aq_visibility.workflow.run import dataset,unpack,objective,seed_all
    from aq_visibility.workflow.model import build_model
    from aq_visibility.dataset.occlusion_dataset import collate_occlusion_batch
    from aq_visibility.losses.climpar_loss import CLIMPPARLoss
    inp=json.loads(Path(a.inputs).read_text())
    try:
        for variant in ['C3','C4-L1','C4b-KL']:
            status(state='RUNNING',variant=variant,pid=os.getpid(),gpu=a.gpu)
            seed_all(42)
            cfg=resolve(variant,pkl_path=inp['pkl'],img_dir=inp['images'],vmamba_pretrained_path=inp['vision_weights'])
            ds=dataset(cfg,'train',a.pairs,True)
            indices=[i for i,n in enumerate(ds.img_ids) if n in ds.occ_by_img and sum(ds.occ_by_img[n]['consist_mask'])>0][:2]
            assert len(indices)==2
            raw=collate_occlusion_batch([ds[i] for i in indices]);b=unpack(raw,'cuda')
            assert b['vis_valid'].sum()>0 and b['consist_mask'].sum()>0
            model=build_model(cfg).cuda().train();criterion=CLIMPPARLoss(config=cfg).cuda()
            locked=json.loads(Path(inp['pretrained_lock']).read_text())
            assert all(sha(path)==expected for path,expected in locked.items())
            assert set(model.pretrained_files.values()).issubset(set(locked.values()))
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg.lr,weight_decay=cfg.weight_decay)
            with torch.amp.autocast('cuda'):
                loss,parts=objective(model,b,criterion,ds.attributes,cfg)
            assert torch.isfinite(loss);loss.backward()
            checks={}
            for prefix in ['query_decoder','query_heads.attr_head','query_heads.vis_head']:
                ps=[p for n,p in model.named_parameters() if n.startswith(prefix+'.') and p.requires_grad]
                checks[prefix]=bool(ps and all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps) and any(p.grad.abs().sum()>0 for p in ps))
            checks['frozen_no_gradient']=all(p.grad is None for p in model.parameters() if not p.requires_grad)
            assert all(checks.values()),checks
            opt.step()
            dump(out/f'{variant}.json',dict(kind='AI_reviewed_pair_diagnostic_not_benchmark',passed=True,checks=checks,
                pair_ids=[ds.img_ids[i] for i in indices],losses={k:float(v.detach()) for k,v in parts.items()},
                pair_manifest_sha256=sha(Path(a.pairs)/'occlusion_pairs_train.pkl')))
            del opt,model,criterion,b,loss,parts;torch.cuda.empty_cache()
        status(state='COMPLETE',variants=['C3','C4-L1','C4b-KL'],scientific_training_complete=False)
    except Exception as e:
        status(state='FAILED',error=repr(e));raise

if __name__=='__main__':main()
