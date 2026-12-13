"""Bounded four-model, five-epoch pilot lane with real-data smoke and GPU lock."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--inputs',required=True);p.add_argument('--gpu',type=int,default=1)
    p.add_argument('--seed',type=int,choices=(42,43,44),default=42)
    p.add_argument('--variants',nargs='+',choices=('C0','C1','C2','C2-Aug'),default=['C0','C2','C1','C2-Aug'])
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    inputs=json.loads(Path(a.inputs).read_text());inputs.pop('pairs',None)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
             TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',
             CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12')
    status=out/'status.json'
    with open(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for variant in a.variants:
                for mode in ('smoke','pilot'):
                    destination=out/f'{variant}_s{a.seed}_{mode}'
                    if (destination/'status.json').exists():
                        prior=json.loads((destination/'status.json').read_text())
                        if prior.get('completed_epoch',0)>=(1 if mode=='smoke' else 5):continue
                    if (out/'STOP_QUEUE').exists():
                        write(status,dict(state='STOPPED',pid=os.getpid()));return
                    for attempt in range(120):
                        line=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}',
                             '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
                        free=int(line.strip())
                        if free>=8500:break
                        write(status,dict(state='WAIT_GPU',gpu=a.gpu,free_mib=free,variant=variant,mode=mode,pid=os.getpid()))
                        time.sleep(30)
                    else:raise RuntimeError('GPU headroom did not recover within one hour')
                    cmd=[sys.executable,'-u','-m','aq_visibility.workflow.run','--variant',variant,
                         '--seed',str(a.seed),'--mode',mode,'--output',str(destination),'--microbatch','8','--workers','2']
                    for key,value in inputs.items():cmd.extend(['--'+key.replace('_','-'),value])
                    if mode=='smoke':cmd.extend(['--smoke-batches','100','--smoke-val-batches','20'])
                    if (destination/'latest.pth').exists():cmd.append('--resume')
                    destination.mkdir(parents=True,exist_ok=True)
                    with (destination/'run.log').open('a') as log:
                        child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT)
                        write(status,dict(state='RUNNING',gpu=a.gpu,variant=variant,seed=a.seed,mode=mode,
                            pid=os.getpid(),child_pid=child.pid,output=str(destination),argv=cmd))
                        rc=child.wait()
                    if rc:raise RuntimeError(f'{variant}/{mode} exit={rc}: see {destination}/run.log')
                    done=json.loads((destination/'status.json').read_text())
                    if done.get('completed_epoch',0)<(1 if mode=='smoke' else 5):
                        write(status,dict(state='STOPPED_AFTER_EPOCH',variant=variant,mode=mode));return
                    if mode=='smoke':
                        stats=json.loads((destination/'epoch_01.json').read_text())
                        reserve=stats['peak_reserved_bytes']/2**20
                        if reserve+2048>free:raise RuntimeError('Smoke leaves less than 2 GiB headroom; do not launch pilot')
            write(status,dict(state='PILOTS_COMPLETE',gpu=a.gpu,pid=os.getpid(),epochs=5))
        except Exception as e:
            write(status,dict(state='FAILED',gpu=a.gpu,error=repr(e),pid=os.getpid()));raise

if __name__=='__main__':main()
