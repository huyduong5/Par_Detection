"""Materialize and execute the 21-run matrix only after reviewed inputs are available."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
from aq_visibility.workflow.protocol import MAIN, dump, resolve, sha
from dataclasses import asdict
import pickle
from aq_visibility.workflow.evidence import SCHEMA


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',required=True,help='JSON with pkl, images, pairs, audit, vision_weights, pretrained_lock, region_map')
    p.add_argument('--output',required=True);p.add_argument('--stage',choices=('pilot','train','eval'),default='pilot')
    p.add_argument('--execute',action='store_true');p.add_argument('--microbatch',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.microbatch<1 or 64%a.microbatch: p.error('--microbatch must divide 64')
    inputs=json.loads(Path(a.inputs).read_text());out=Path(a.output)
    required=('pkl','images','pairs','audit','vision_weights','pretrained_lock','region_map')
    if set(inputs)!=set(required): raise ValueError(f'Inputs require exactly {required}')
    definitions=[]
    commands=[]
    for variant in MAIN:
        for seed in (42,43,44):
            run=out/f'{variant}_s{seed}'
            cmd=[sys.executable,'-m','aq_visibility.workflow.run','--variant',variant,'--seed',str(seed),
                 '--output',str(run),'--mode',a.stage,'--microbatch',str(a.microbatch),'--workers',str(a.workers)]
            for key,value in inputs.items(): cmd.extend(['--'+key.replace('_','-'),value])
            if a.stage=='train' or (run/'latest.pth').exists(): cmd.append('--resume')
            if a.stage=='eval': cmd.extend(['--split','test','--checkpoint',str(run/'best.pth')])
            commands.append(dict(variant=variant,seed=seed,argv=cmd))
            cfg=resolve(variant,seed,pkl_path=str(Path(inputs['pkl']).resolve()),
                img_dir=str(Path(inputs['images']).resolve()),output_dir=str(run.resolve()),
                vmamba_pretrained_path=str(Path(inputs['vision_weights']).resolve()),
                batch_size=a.microbatch,grad_accum_steps=64//a.microbatch,num_workers=a.workers)
            cfg.body_region_map_path=str(Path(inputs['region_map']).resolve())
            cfg.occlusion_pkl_path=str((Path(inputs['pairs'])/'occlusion_pairs_train.pkl').resolve())
            cfg.occlusion_img_dir=str((Path(inputs['pairs'])/'occlusion_images').resolve())
            definitions.append(asdict(cfg))
    dump(out/f'commands_{a.stage}.json',commands)
    dump(out/'matrix.json',definitions)
    if not a.execute:
        print(f'Prepared {len(commands)} commands; no training launched.'); return
    audit=json.loads(Path(inputs['audit']).read_text())
    if not audit.get('passed') or audit.get('split_sha256')!=sha(inputs['pkl']):
        raise ValueError('Passing data audit required before launching matrix')
    for split in ('train','val','test'):
        with (Path(inputs['pairs'])/f'occlusion_pairs_{split}.pkl').open('rb') as f: manifest=pickle.load(f)
        if manifest.get('schema')!=SCHEMA or manifest.get('split_sha256')!=sha(inputs['pkl']):
            raise ValueError('Reviewed pairs required for the entire matrix')
        rows=list(manifest['by_imgname'].values())
        if not rows or sum(sum(r['vis_valid']) for r in rows)==0 or sum(sum(r['consist_mask']) for r in rows)==0:
            raise ValueError(f'Empty visibility/intact supervision for {split}; do not launch partial matrix')
    for job in commands:
        run=out/f"{job['variant']}_s{job['seed']}"
        if a.stage=='train':
            status=json.loads((run/'status.json').read_text())
            if status.get('completed_epoch',0)<5 or status.get('mode') not in ('pilot','train'):
                raise ValueError(f'{run}: completed five-epoch pilot required')
        if a.stage=='eval':
            status=json.loads((run/'status.json').read_text())
            if not status.get('full_training_complete'): raise ValueError('Test evaluation requires full training')
        run.mkdir(parents=True,exist_ok=True)
        with (run/f'{a.stage}.log').open('a') as log:
            subprocess.run(job['argv'],stdout=log,stderr=subprocess.STDOUT,check=True)
        if (out/'STOP_QUEUE').exists(): break

if __name__=='__main__': main()
