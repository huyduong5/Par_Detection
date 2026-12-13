import argparse,contextlib,json,unittest
from pathlib import Path
from eopar.train.runtime import write_json,digest,environment_identity
from experiments.par_quality_eval.evaluate import identity,load_model
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--pilot',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'cpu_tests.log').open('w') as log,contextlib.redirect_stdout(log):
  tests=unittest.TextTestRunner(stream=log,verbosity=2).run(unittest.defaultTestLoader.discover('experiments/par_quality_eval/tests',pattern='test_*.py'))
 if not tests.wasSuccessful() or tests.skipped:raise SystemExit('CPU tests failed')
 # Strict weight loading on CPU; Mamba/Triton import requires a visible CUDA driver.
 # No model forward/backward is run on a GPU during this adapter preflight.
 model,c,path,sha,attrs,epoch,reference=load_model(a.pilot,'clean',a.output/'real_cpu_model')
 if len(attrs)!=57 or any(p.device.type!='cpu' for p in model.parameters()):raise ValueError('Invalid CPU preflight model')
 write_json(a.output/'cpu.json',dict(state='PASS',tests=tests.testsRun,source_hashes=identity(),environment=environment_identity(),real_cpu_strict_load=dict(state='PASS',checkpoint_sha256=sha,selected_epoch=epoch,attributes=len(attrs)),note='CPU adapter preflight; clean GPU numerical parity is mandatory during evaluation'))
