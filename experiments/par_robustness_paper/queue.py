"""Run the matched validation pilots after a real-GPU smoke for every variant."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from eopar.train.runtime import write_json

VARIANTS = ('P1','B2','P0','B1_pair','B1','B0')


def launch(root, variant, batch, smoke):
    destination = root/('smoke' if smoke else 'pilot')/f'b{batch}'/variant
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination/'complete.json'
    if marker.exists():
        return
    end = time.monotonic()+86400
    while time.monotonic()<end:
        samples = subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],
            text=True,timeout=10)
        for line in samples.splitlines():
            gpu,free = map(int,line.split(','))
            if free<12000:
                continue
            with Path(f'/tmp/eopar-{os.getuid()}-gpu{gpu}.lock').open('a') as lock:
                try:
                    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CC='/usr/bin/gcc-12',
                           CXX='/usr/bin/g++-12',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                           OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false')
                wrapper = ("import runpy,torch;torch.cuda.set_per_process_memory_fraction(.34,0);"
                           "runpy.run_module('experiments.par_robustness_paper.pilot',run_name='__main__')")
                args = [sys.executable,'-u','-c',wrapper,'--variant',variant,'--batch',str(batch),
                        '--output',str(destination)]
                if smoke:
                    args.append('--smoke')
                write_json(root/'status.json',dict(state='SMOKE' if smoke else 'PILOT',gpu=gpu,
                           variant=variant,batch=batch,pid=os.getpid()))
                log = destination/'run.log'
                with log.open('w') as handle:
                    rc = subprocess.run(args,env=env,stdout=handle,stderr=subprocess.STDOUT).returncode
                if rc:
                    if smoke and 'out of memory' in log.read_text().lower():
                        raise MemoryError(str(log))
                    raise RuntimeError(str(log))
                expected = 'PASS_SMOKE' if smoke else 'PILOT_COMPLETE'
                if json.loads(marker.read_text())['state']!=expected:
                    raise ValueError('Incomplete run')
                return
        write_json(root/'status.json',dict(state='WAIT_GPU',variant=variant,batch=batch,pid=os.getpid()))
        time.sleep(30)
    raise TimeoutError('GPU unavailable')


def decision(root,batch):
    metrics = {}
    for v in VARIANTS:
        run = root/'pilot'/f'b{batch}'/v
        doc = json.loads((run/'complete.json').read_text())
        from eopar.train.runtime import digest
        if doc['checkpoint_sha256']!=digest(run/'best.pth'):
            raise ValueError('Pilot checkpoint digest changed')
        for tag,result in doc['metrics'].items():
            if result['predictions_sha256']!=digest(run/f'val_{tag}.npz'):
                raise ValueError('Pilot prediction digest changed')
        metrics[v] = {k:100*s['mA'] for k,s in doc['metrics'].items()}
    mean = {k:sum(m[x] for x in ('x2','x4','x8'))/3 for k,m in metrics.items()}
    shuffle = sum(metrics['P1'][x+'_shuffled'] for x in ('x2','x4','x8'))/3
    passed = (mean['P1']-mean['B2']>=1 and metrics['P1']['clean']-metrics['B2']['clean']>=-.5
              and mean['P1']>mean['P0'] and mean['P1']>shuffle)
    write_json(root/'decision.json',dict(metrics=metrics,mean_degraded_mA=mean,shuffled_mA=shuffle,
               passed=passed,next_branch='method' if passed else 'empirical'))


def run(root):
    root.mkdir(parents=True,exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for batch in (16,8):
                try:
                    for v in VARIANTS:
                        launch(root,v,batch,True)
                    break
                except MemoryError:
                    if batch==8:
                        raise
            for v in VARIANTS:
                launch(root,v,batch,False)
            decision(root,batch)
            write_json(root/'status.json',dict(state='PILOT_COMPLETE',batch=batch,pid=os.getpid()))
        except Exception as exc:
            write_json(root/'status.json',dict(state='FAILED',error=repr(exc),pid=os.getpid()))
            raise


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    run(parser.parse_args().output)
