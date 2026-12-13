import os,sys,json,subprocess,fcntl
from pathlib import Path
import torch
from eopar.train.runtime import ROOT,write_json
from experiments.par_quality_final_eval.evaluate import identity,completed_checkpoint
project=Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
out=project/'experiments/par_quality_final_eval/outputs/v1';out.mkdir(parents=True,exist_ok=True)
def status(state,**kw):write_json(out/'worker_status.json',dict(state=state,pid=os.getpid(),gpu=1,**kw))
try:
 status('PREFLIGHT')
 test=subprocess.run([sys.executable,'-m','unittest','discover','-s','experiments/par_quality_eval/tests','-v'],stdout=(out/'tests.log').open('w'),stderr=subprocess.STDOUT)
 if test.returncode:raise RuntimeError('Evaluator regression failed')
 for mode in ['clean','mixed']:
  path,sha,s,ref=completed_checkpoint(project/f'experiments/par_quality_recovery/outputs/v1/{mode}/train',mode)
  write_json(out/f'{mode}_checkpoint_audit.json',dict(state='PASS',sha256=sha,epoch=s['epoch'],best=s['best']))
 write_json(out/'cpu.json',dict(state='PASS',source_hashes=identity(),tests='Existing evaluator regressions plus 30-epoch checkpoint/provenance/finite audits'))
 with Path(f'/tmp/eopar-{os.getuid()}-gpu1.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
  for mode in ['clean','mixed']:
   free=int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if free<12000:raise RuntimeError('Insufficient free memory; no shared evaluation started')
   status('RUNNING_VALIDATION',mode=mode)
   wrapper="import sys,runpy,torch;torch.cuda.set_per_process_memory_fraction(.34,0);sys.argv=['evaluate',*sys.argv[1:]];runpy.run_module('experiments.par_quality_final_eval.evaluate',run_name='__main__')"
   args=[sys.executable,'-u','-c',wrapper,'--pilot',str(project/f'experiments/par_quality_recovery/outputs/v1/{mode}/train'),'--mode',mode,'--manifest',str(project/'data/robustness/par_resolution_v1/manifests/index.json'),'--output',str(out/mode),'--cpu-report',str(out/'cpu.json')]
   with (out/f'{mode}.log').open('w') as log:result=subprocess.run(args,env=env,stdout=log,stderr=subprocess.STDOUT)
   if result.returncode:raise RuntimeError(f'{mode} evaluation failed; see log')
 status('COMPLETE')
except Exception as e:status('FAILED',error=repr(e));raise
