import argparse,unittest,json,contextlib
from pathlib import Path
from experiments.par_quality_train.run import identity
from eopar.train.runtime import ROOT,environment_identity,write_json
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
 with (a.output/'cpu_tests.log').open('w') as f,contextlib.redirect_stdout(f):
  suite=unittest.TestSuite([unittest.defaultTestLoader.discover(str(ROOT/'eopar/tests'),top_level_dir=str(ROOT)),unittest.defaultTestLoader.discover(str(ROOT/'experiments/par_quality_train/tests'),top_level_dir=str(ROOT))])
  result=unittest.TextTestRunner(stream=f,verbosity=2).run(suite)
 write_json(a.output/'cpu.json',dict(state='PASS' if result.wasSuccessful() and not result.skipped else 'FAIL',tests=result.testsRun,source_hashes=identity(),environment=environment_identity()))
 if not result.wasSuccessful() or result.skipped:raise SystemExit(1)
