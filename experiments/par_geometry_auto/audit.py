"""Pose-only geometry screening; never emits reviewed labels or a training gate."""
import argparse,hashlib,json,math
from pathlib import Path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def audit(root):
 mpath=root/'viewer_manifest.json';ppath=root/'pose_suggestions.json'
 m=json.loads(mpath.read_text());p=json.loads(ppath.read_text())
 if p['manifest_sha256']!=sha(mpath):raise ValueError('Manifest hash mismatch')
 rows=m['images']; poses={r['image_id']:r for r in p['records']}
 if len(poses)!=len(p['records']) or len({r['image_id'] for r in rows})!=len(rows) or set(poses)!={r['image_id'] for r in rows}:raise ValueError('Duplicate/missing IDs')
 groups={'head':[0,1,2,3,4],'upper':[5,6],'lower':[11,12,13,14],'shoes':[15,16]}
 records=[];counts={}
 for row in rows:
  q=poses[row['image_id']]
  if q['source_sha256']!=row['source_sha256'] or q['preview_sha256']!=row['preview_sha256']:raise ValueError('Image binding mismatch')
  image=root/row['preview_path']
  if not image.resolve().is_relative_to(root.resolve()) or sha(image)!=row['preview_sha256']:raise ValueError('Preview changed')
  k=q['keypoints']
  if len(k)!=17 or any(len(t)!=3 or not all(math.isfinite(v) for v in t) for t in k):raise ValueError('Invalid keypoints')
  result={}
  for name,ids in groups.items():
   x0,y0,x1,y1=row['bands'][name]
   points=[k[i] for i in ids]; confident=[t for t in points if t[2]>=.6]
   inside=[t for t in confident if x0<=t[0]<x1 and y0<=t[1]<y1]
   candidate=len(confident)==len(points) and len(inside)==len(points)
   result[name]={'pose_candidate_only':candidate,'confident_points':len(confident),'points_inside_exact_band':len(inside),'required_points':len(points)}
   key=row['split']+'/'+name;counts[key]=counts.get(key,0)+int(candidate)
  records.append({'image_id':row['image_id'],'split':row['split'],'screening':result})
 return {'state':'AUTOMATED_SCREENING_NOT_REVIEWED_NOT_FOR_TRAINING','manifest_sha256':sha(mpath),'pose_sha256':sha(ppath),'method':'All specified COCO points confidence >=0.6 and inside exact fixed band; heuristic only, no human validity or observability claims','candidate_counts':counts,'records':records}
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--cohort',type=Path,required=True);a.add_argument('--output',type=Path,required=True);v=a.parse_args();r=audit(v.cohort);v.output.parent.mkdir(parents=True,exist_ok=True);v.output.write_text(json.dumps(r,ensure_ascii=False,indent=2));print(json.dumps(r['candidate_counts']))
