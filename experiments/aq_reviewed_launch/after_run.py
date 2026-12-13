"""Start a classification control only after a prerequisite completes successfully."""
import argparse
import json
from pathlib import Path
import os
import subprocess
import sys
import time


def main():
    p=argparse.ArgumentParser();p.add_argument('--prerequisite',required=True);p.add_argument('--output',required=True)
    p.add_argument('--root',required=True);p.add_argument('--inputs',required=True);p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--variant',required=True);p.add_argument('--seed',type=int,required=True)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    def status(**kw):
        f=out/'queue.tmp';f.write_text(json.dumps(dict(pid=os.getpid(),**kw),indent=2));f.replace(out/'queue_status.json')
    try:
        prior=Path(a.prerequisite)
        for _ in range(2880):
            s=json.loads((prior/'status.json').read_text())
            if s.get('full_training_complete'):break
            for n in ['launcher_status.json','continuation_status.json']:
                if (prior/n).exists() and json.loads((prior/n).read_text()).get('state')=='FAILED':raise RuntimeError('Prerequisite failed; inspect before continuing')
            status(state='WAIT_PREREQUISITE',prerequisite=str(prior),epoch=s.get('epoch'));time.sleep(60)
        else:raise RuntimeError('Prerequisite wait exceeded 48 hours')
        for _ in range(1440):
            free=int(subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
            if free>=8500:break
            status(state='WAIT_MEMORY',free_mib=free);time.sleep(60)
        else:raise RuntimeError('Memory wait exceeded 24 hours')
        cmd=[sys.executable,'-u',str(Path(__file__).with_name('train_single.py')),'--root',a.root,'--inputs',a.inputs,'--output',str(out),'--gpu',str(a.gpu),'--variant',a.variant,'--seed',str(a.seed)]
        status(state='STARTING',argv=cmd)
        subprocess.run(cmd,check=True)
        status(state='COMPLETE')
    except Exception as e:
        status(state='FAILED',error=repr(e));raise

if __name__=='__main__':main()
