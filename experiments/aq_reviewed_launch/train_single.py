"""Launch one classification control with a cooperative GPU lock and explicit status."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--output',required=True)
    p.add_argument('--inputs',required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--variant',choices=['C0','C1','C2','C2-Aug'],required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    def status(**kw):
        f=out/'launcher.tmp';f.write_text(json.dumps(kw,indent=2));f.replace(out/'launcher_status.json')
    with open(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            assert not (out/'manifest.json').exists(),'Existing run: use explicit resume'
            free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            assert free>=8500,f'Insufficient headroom {free}'
            inputs=json.loads(Path(a.inputs).read_text());inputs.pop('pairs',None)
            cmd=[sys.executable,'-u','-m','aq_visibility.workflow.run','--variant',a.variant,'--seed',str(a.seed),'--mode','train','--output',str(out),'--microbatch','8','--workers','2']
            for k,v in inputs.items():cmd.extend(['--'+k.replace('_','-'),v])
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12')
            with (out/'run.log').open('a') as log:
                child=subprocess.Popen(cmd,cwd=a.root,env=env,stdout=log,stderr=subprocess.STDOUT)
                status(state='RUNNING',gpu=a.gpu,pid=os.getpid(),child_pid=child.pid,argv=cmd)
                rc=child.wait()
            if rc:raise RuntimeError(f'Trainer exited {rc}')
            done=json.loads((out/'status.json').read_text());status(state='COMPLETE' if done.get('full_training_complete') else 'STOPPED_AFTER_EPOCH',result=done)
        except Exception as e:
            status(state='FAILED',error=repr(e));raise

if __name__=='__main__':main()
