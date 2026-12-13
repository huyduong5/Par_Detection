import argparse,fcntl,json,os,signal,subprocess,sys,time,hashlib
from pathlib import Path
from eopar.train.runtime import ROOT,write_json
from eopar.scripts.queue import idle
from .run import identity

PROJECT=Path('/mnt/data8tb/huydq/projects/Pedestrain-Attribute-Recognition')
WRAPPER="import sys,runpy,torch;module=sys.argv[1];sys.argv=[module,*sys.argv[2:]];torch.cuda.set_per_process_memory_fraction(.85,0);runpy.run_module(module,run_name='__main__')"

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[0,1],required=True);p.add_argument('--mode',choices=['clean','mixed'],required=True);p.add_argument('--source',required=True);p.add_argument('--best-source',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-report',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);status=a.output/'worker_status.json';child=None;deadline=time.monotonic()+24*3600
 def record(state,**kw):write_json(status,dict(state=state,pid=os.getpid(),gpu=a.gpu,mode=a.mode,maximum_epochs=30,execution='dedicated_gpu',batch_size=16,loader_workers=8,**kw))
 def stop(sig,frame):
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  record('STOPPED');raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def verify():
  cpu=json.loads(a.cpu_report.read_text())
  if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Recovery CPU evidence stale')
 def wait_idle():
  while True:
   record('WAITING_FOR_IDLE_GPU')
   if idle(a.gpu,18000):
    time.sleep(3)
    if idle(a.gpu,18000):return
   if time.monotonic()>deadline:raise TimeoutError('Dedicated GPU wait timed out')
   time.sleep(20)
 try:
  verify()
  with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
   fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   for action in ('smoke','train'):
    wait_idle();verify();env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    args=['--mode',a.mode,'--source',a.source,'--best-source',a.best_source,'--output',str(a.output/action),'--cpu-report',str(a.cpu_report),'--action',action]
    if action=='train' and (a.output/action/'latest.pth').exists():args+=['--resume']
    with (a.output/(action+'.log')).open('w') as log:
     child=subprocess.Popen([sys.executable,'-u','-c',WRAPPER,'experiments.par_quality_recovery.run',*args],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     record('RUNNING_'+action.upper(),child_pid=child.pid,allocator_fraction=.85)
     low=0
     while child.poll() is None:
      try:
       row=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.free,utilization.gpu,power.draw','--format=csv,noheader,nounits'],text=True,timeout=10).strip().split(',');free=int(row[0]);util=int(row[1]);power=float(row[2]);low=low+1 if free<2048 else 0
      except Exception:free=util=power=None;low+=1
      record('RUNNING_'+action.upper(),child_pid=child.pid,free_mib=free,utilization=util,power_watts=power,pressure_samples=low,allocator_fraction=.85)
      if low>=3:
       os.killpg(child.pid,signal.SIGTERM);child.wait(timeout=20);raise RuntimeError('Own PAR child stopped on persistent memory/query pressure')
      time.sleep(10)
     code=child.wait()
    if code:record('FAILED',stage=action,returncode=code);return
   record('TRAIN_COMPLETE',completed_epochs=30)
 except Exception as e:record('FAILED',error=repr(e));raise
if __name__=='__main__':main()
