"""Wait for an idle GPU, smoke-test this exact control, then pilot <=5 epochs."""
import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from experiments.par_quality_train.run import identity
from eopar.train.runtime import ROOT,write_json,environment_identity
from eopar.scripts.queue import idle

def wait_for_idle(gpu,deadline,record):
 while True:
  record('WAITING_FOR_IDLE_GPU')
  if idle(gpu,18000):
   time.sleep(5)
   if idle(gpu,18000):return
  if time.monotonic()>deadline:raise TimeoutError('GPU wait exceeded 24-hour budget')
  time.sleep(30)

def main():
 p=argparse.ArgumentParser(__doc__);p.add_argument('--gpu',type=int,choices=[0,1],required=True);p.add_argument('--mode',choices=['clean','mixed'],required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-report',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);child=None
 status=a.output/(a.mode+'_worker.json')
 def record(state,**kw):write_json(status,dict(state=state,gpu=a.gpu,mode=a.mode,pid=os.getpid(),**kw))
 def stop(sig,frame):
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  record('STOPPED');raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def verify():
  r=json.loads(a.cpu_report.read_text())
  if r['state']!='PASS' or r['source_hashes']!=identity() or r['environment']!=environment_identity():raise ValueError('Stale/failed CPU verification')
 try:
  verify();deadline=time.monotonic()+24*3600
  with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
   while True:
    record('WAITING_FOR_LOCK')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:
     if time.monotonic()>deadline:record('WAIT_TIMEOUT');return
     time.sleep(30)
   wait_for_idle(a.gpu,deadline,record)
   verify()
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
   for action in ('smoke','pilot'):
    if action=='pilot':wait_for_idle(a.gpu,deadline,record)
    verify();out=a.output/(a.mode+'_'+action)
    with (a.output/(a.mode+'_'+action+'.log')).open('w') as log:
     child=subprocess.Popen([sys.executable,'-u','-m','experiments.par_quality_train.run','--mode',a.mode,'--action',action,'--output',str(out),'--cpu-report',str(a.cpu_report)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
     record('RUNNING_'+action.upper(),child_pid=child.pid)
     code=child.wait()
    if code:record('FAILED',stage=action,returncode=code);return
   record('PILOT_COMPLETE',epochs=5,not_eopar=True)
 except TimeoutError as e:record('WAIT_TIMEOUT',error=str(e))
 except Exception as e:record('FAILED',error=repr(e));raise
if __name__=='__main__':main()
