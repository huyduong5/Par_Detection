"""Resume an existing matched pilot to epoch 30 without changing its identity."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2)+'\n');tmp.replace(path)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--run',required=True)
    p.add_argument('--inputs',required=True);p.add_argument('--gpu',type=int,required=True)
    a=p.parse_args();run=Path(a.run)
    manifest=json.loads((run/'manifest.json').read_text());cfg=manifest['config']
    prior=json.loads((run/'status.json').read_text())
    if manifest.get('diagnostic_smoke') or prior.get('completed_epoch',0)<5:
        raise ValueError('A completed scientific pilot is required')
    if prior.get('completed_epoch',0)>=30:
        print('Training already complete');return
    if not (run/'latest.pth').is_file():raise FileNotFoundError('Missing resume checkpoint')
    inputs=json.loads(Path(a.inputs).read_text())
    if not cfg['use_visibility']:inputs.pop('pairs',None)
    status=run/'continuation_status.json'
    with open(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}',
                '--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            required=json.loads((run/'epoch_05.json').read_text()).get('peak_reserved_bytes',0)/2**20+2048
            if free<max(8500,required):raise RuntimeError(f'Insufficient headroom: {free} MiB available, {required} required')
            cmd=[sys.executable,'-u','-m','aq_visibility.workflow.run','--variant',cfg['variant_id'],
                '--seed',str(cfg['seed']),'--mode','train','--resume','--output',str(run),
                '--microbatch',str(cfg['batch_size']),'--workers',str(cfg['num_workers'])]
            for key,value in inputs.items():cmd.extend(['--'+key.replace('_','-'),value])
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12')
            with (run/'continue_train.log').open('a') as log:
                child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT)
                write(status,dict(state='RUNNING',gpu=a.gpu,pid=os.getpid(),child_pid=child.pid,
                    resume_after_epoch=prior['completed_epoch'],target_epoch=30,argv=cmd,started_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
                rc=child.wait()
            if rc:raise RuntimeError(f'Trainer exited {rc}; see continue_train.log')
            result=json.loads((run/'status.json').read_text())
            write(status,dict(state='COMPLETE' if result.get('full_training_complete') else 'STOPPED_AFTER_EPOCH',
                gpu=a.gpu,completed_epoch=result.get('completed_epoch'),target_epoch=30))
        except Exception as error:
            write(status,dict(state='FAILED',gpu=a.gpu,error=repr(error)));raise

if __name__=='__main__':main()
