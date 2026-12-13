import argparse,fcntl,json,os,signal,subprocess,sys,time
from pathlib import Path
from experiments.par_quality_eval.evaluate import identity
from eopar.train.runtime import ROOT,write_json
from eopar.scripts.queue import idle

def main():
 p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,choices=[0,1],required=True);p.add_argument('--mode',choices=['clean','mixed'],required=True);p.add_argument('--pilot',type=Path,required=True);p.add_argument('--manifest',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--cpu-report',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);child=None;status=a.output/'worker_status.json';deadline=time.monotonic()+24*3600
 def record(state,**kw):write_json(status,dict(state=state,gpu=a.gpu,mode=a.mode,pid=os.getpid(),**kw))
 def stop(sig,frame):
  if child is not None and child.poll() is None:
   os.killpg(child.pid,signal.SIGTERM)
   try:child.wait(timeout=20)
   except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  record('STOPPED');raise SystemExit(128+sig)
 signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
 def verify():
  cpu=json.loads(a.cpu_report.read_text())
  if cpu.get('state')!='PASS' or cpu.get('source_hashes')!=identity():raise ValueError('Evaluation source/CPU preflight changed')
 try:
  verify()
  while True:
   f=a.pilot/'status.json';s=json.loads(f.read_text()) if f.exists() else {}
   if s.get('state')=='PILOT_COMPLETE':break
   if s.get('state')=='FAILED':raise ValueError('Upstream training failed')
   record('WAITING_FOR_COMPLETED_PILOT')
   if time.monotonic()>deadline:raise TimeoutError('Training wait timeout')
   time.sleep(30)
  with Path(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock').open('w') as lock:
   while True:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);break
    except BlockingIOError:
     record('WAITING_FOR_LOCK')
     if time.monotonic()>deadline:raise TimeoutError('Lock wait timeout')
     time.sleep(30)
   while True:
    record('WAITING_FOR_IDLE_GPU')
    if idle(a.gpu,18000):
     time.sleep(5)
     if idle(a.gpu,18000):break
    if time.monotonic()>deadline:raise TimeoutError('GPU wait timeout')
    time.sleep(30)
   verify();env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(a.gpu),CC='/usr/bin/gcc-12',CXX='/usr/bin/g++-12',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
   with (a.output/'run.log').open('w') as log:
    child=subprocess.Popen([sys.executable,'-u','-m','experiments.par_quality_eval.evaluate','--pilot',str(a.pilot),'--mode',a.mode,'--manifest',a.manifest,'--output',str(a.output/'results'),'--cpu-report',str(a.cpu_report)],cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record('RUNNING_VALIDATION',child_pid=child.pid);code=child.wait()
   record('COMPLETE' if code==0 else 'FAILED',returncode=code)
 except TimeoutError as e:record('WAIT_TIMEOUT',error=str(e))
 except Exception as e:record('FAILED',error=repr(e));raise
if __name__=='__main__':main()
