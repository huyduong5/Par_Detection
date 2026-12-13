"""One-shot CPU report after both validation-only resolution jobs complete."""
import argparse,json,time,hashlib
from pathlib import Path
import numpy as np
from experiments.par_resolution.analyze import paired_bootstrap
from eopar.eval.metrics import par_metrics


def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''):h.update(b)
 return h.hexdigest()


def analyze(root,output,draws=2000):
 root,output=Path(root),Path(output);output.mkdir(parents=True,exist_ok=True);data={};rows=[];comparisons=[];inputs={}
 for mode in ('clean','mixed'):
  folder=root/mode/'results';marker=folder/'complete.json';complete=json.loads(marker.read_text());inputs[str(marker)]=sha(marker)
  if complete.get('state')!='COMPLETE' or complete['evidence'].get('split')!='val':raise ValueError('Missing validation completion')
  data[mode]={}
  for tag in ('clean','x2','x4','x8'):
   result_path=folder/f'val_{tag}.json';npz=result_path.with_suffix('.npz')
   if sha(result_path)!=complete['results'][tag]:raise ValueError('Result hash changed')
   r=json.loads(result_path.read_text())
   if r['evidence']!=complete['evidence'] or sha(npz)!=r['predictions_sha256']:raise ValueError('Prediction provenance changed')
   with np.load(npz,allow_pickle=False) as f:a={k:f[k] for k in f.files}
   if par_metrics(a['clean'],a['labels'])!=r['par']:raise ValueError('Metric roundtrip differs')
   inputs[str(npz)]=sha(npz);data[mode][tag]=a
   rows.append(dict(mode=mode,scale=tag,mA_pp=100*r['par']['mA'],F1_mean_instance_pp=100*r['par']['instance_f1_mean'],n=r['samples'],selected_epoch=complete['evidence']['selected_epoch']))
 for tag in ('clean','x2','x4','x8'):
  a,b=data['clean'][tag],data['mixed'][tag]
  for key in ('names','attributes','labels'):
   if not np.array_equal(a[key],b[key]):raise ValueError('Unpaired method comparison: '+key)
  comparisons.append(dict(scale=tag,candidate='mixed',reference='clean',**paired_bootstrap(a['clean'],b['clean'],a['labels'],draws=draws)))
 report=dict(state='COMPLETE',split='validation',rows=rows,paired_bootstrap=comparisons,input_hashes=inputs,analysis_source_sha256=sha(__file__),note='Exploratory validation analysis, one seed, 5-epoch controls; pointwise image-bootstrap CI, no multiplicity correction or seed-level uncertainty. Not EOPAR/SOTA evidence.')
 lines=['# Pilot classification — validation resolution','', 'Cùng seed 42, ngân sách 5 epoch; checkpoint chọn bằng clean validation mA. Không dùng test.', '', '| Mode | Mức | mA (%) | Mean-instance F1 (%) | N |','|---|---|---:|---:|---:|']
 for r in rows:lines.append(f"| {r['mode']} | {r['scale']} | {r['mA_pp']:.3f} | {r['F1_mean_instance_pp']:.3f} | {r['n']} |")
 lines+=['','## So sánh ghép cặp mixed − clean','','| Mức | Δ mA (điểm %) | CI 95% theo ảnh |','|---|---:|---|']
 for c in comparisons:lines.append(f"| {c['scale']} | {c['delta_mA_pp']:+.3f} | [{c['ci95_pp'][0]:+.3f}, {c['ci95_pp'][1]:+.3f}] |")
 lines+=['','CI hậu nghiệm theo ảnh, chưa hiệu chỉnh nhiều so sánh; không thay thế biến thiên giữa seed.','Đây là classification controls, không gọi là kết quả EOPAR hoặc so trực tiếp với baseline 30 epoch.','Hiệu năng dưới giảm độ phân giải và clean performance cần được báo cùng nhau.']
 (output/'REPORT.md').write_text('\n'.join(lines)+'\n');(output/'comparison.json').write_text(json.dumps(report,indent=2))
 return report


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--watch',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+24*3600
 try:
  while not all((a.root/mode/'results/complete.json').exists() for mode in ('clean','mixed')):
   if not a.watch:raise ValueError('Both validation evaluations must complete first')
   for mode in ('clean','mixed'):
    f=a.root/mode/'worker_status.json'
    if f.exists() and json.loads(f.read_text()).get('state') in ('FAILED','STOPPED','WAIT_TIMEOUT'):raise ValueError('Upstream evaluation failed/stopped')
   (a.output/'status.json').write_text(json.dumps(dict(state='WAITING_FOR_VALIDATION_RESULTS')))
   if time.monotonic()>deadline:raise TimeoutError('Validation analysis wait timed out')
   time.sleep(20)
  analyze(a.root,a.output);(a.output/'status.json').write_text(json.dumps(dict(state='COMPLETE')))
 except Exception as e:
  (a.output/'status.json').write_text(json.dumps(dict(state='FAILED',error=repr(e))));raise
