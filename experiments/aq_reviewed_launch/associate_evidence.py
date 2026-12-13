"""Associate SAM3 parts to a candidate target person; no automatic visibility approval."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np


def associate(record, arrays):
    persons=arrays['person_masks'].astype(bool)
    if len(persons)==0:
        return dict(target=None,state='needs_visual_review',reason='person_not_detected',regions={})
    h,w=persons.shape[-2:]
    # A crop-centered, large person is only a proposal; ambiguity remains explicit.
    ranking=[]
    for i,mask in enumerate(persons):
        ys,xs=np.where(mask)
        if not len(xs):ranking.append((0.,i));continue
        distance=np.hypot((xs.mean()/w-.5),(ys.mean()/h-.5))
        ranking.append((float(mask.mean()/(1+2*distance)),i))
    ranking.sort(reverse=True);best,index=ranking[0]
    if best==0:return dict(target=None,state='needs_visual_review',reason='empty_person_masks',regions={})
    ambiguous=len(ranking)>1 and ranking[1][0]>=.8*best
    person=persons[index];regions={}
    for region in ('head','upper','lower','skirt','shoes','glasses'):
        options=[]
        for j,part in enumerate(arrays[region+'_masks'].astype(bool)):
            area=int(part.sum())
            if not area:continue
            ownership=[float((part&m).sum()/area) for m in persons]
            if ownership[index]<.8 or any(v>ownership[index]-.1 for k,v in enumerate(ownership) if k!=index):continue
            ys,xs=np.where(part)
            options.append(dict(instance=j,box=[int(xs.min()),int(ys.min()),int(xs.max()+1),int(ys.max()+1)],
                target_overlap=ownership[index],relative_area=float(area/max(1,person.sum())),
                sam_score=record['detections'][region]['scores'][j]))
        regions[region]=dict(candidates=options,geometry='uncertain',visibility='uncertain',
            reason='requires_visual_review' if options else 'no_unambiguous_target_part_detection')
    return dict(target=index,target_ambiguous=ambiguous,state='needs_visual_review',
                reason='multiple_similar_person_candidates' if ambiguous else 'target_selection_is_heuristic',regions=regions)


def main():
    p=argparse.ArgumentParser();p.add_argument('--proposals',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();root=Path(a.proposals);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    totals=dict(images=0,no_person=0,ambiguous_target=0,with_part_candidates=0)
    rows=[]
    for source in sorted((root/'records').glob('*.json')):
        record=json.loads(source.read_text())
        with np.load(root/record['masks']) as arrays:selection=associate(record,arrays)
        row=dict(source_id=record['source_id'],partition=record['partition'],source_sha256=record['source_sha256'],
                 proposal_record_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 label_origin='segmentation_proposal',eligible_for_visibility_loss=False,**selection)
        (out/source.name).write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
        totals['images']+=1;totals['no_person']+=selection['target'] is None
        totals['ambiguous_target']+=bool(selection.get('target_ambiguous',False))
        totals['with_part_candidates']+=any(r['candidates'] for r in selection['regions'].values())
    report=dict(state='ASSOCIATED_AWAITING_VISUAL_REVIEW',eligible_for_visibility_loss=False,counts=totals,
                by_split={s:sum(r['partition']==s for r in rows) for s in ('train','val','test')})
    (out/'summary.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))

if __name__=='__main__':main()
