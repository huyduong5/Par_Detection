"""Audited numerical-fix continuation into a separate run; preserve the source run."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import torch


def main():
    p=argparse.ArgumentParser();p.add_argument('--old-root',required=True);p.add_argument('--new-root',required=True)
    p.add_argument('--source',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();old=Path(a.old_root).resolve();new=Path(a.new_root).resolve();src=Path(a.source).resolve();dst=Path(a.output).resolve()
    assert not dst.exists(),'Do not overwrite an existing migration'
    sys.path.insert(0,str(new));torch.set_num_threads(4)
    from aq_visibility.workflow.protocol import source_hashes,sha
    before=source_hashes(old);after=source_hashes(new)
    changed=[k for k in sorted(set(before)|set(after)) if before.get(k)!=after.get(k)]
    assert changed==['aq_visibility/losses/climpar_loss.py'],changed
    c=torch.load(src/'latest.pth',map_location='cpu',weights_only=False)
    assert 5<=c['epoch']<30
    assert c['identity']['source']==before
    assert not c['identity']['config']['use_visibility']
    assert all(torch.isfinite(t).all() for t in c['model'].values() if torch.is_tensor(t) and t.is_floating_point())
    parent=c['identity'];identity=json.loads(json.dumps(parent));identity['source']=after
    identity['config']['output_dir']=str(dst);relocations={}
    for key in ['domain_tokens_path','attr_freq_path','background_ckpt','occlusion_pkl_path','occlusion_img_dir']:
        v=identity['config'][key];updated=v.replace(str(old)+'/',str(new)+'/')
        identity['config'][key]=updated;relocations[key]=[v,updated]
    dst.mkdir(parents=True)
    for name in ['latest.pth','best.pth']:
        checkpoint=c if name=='latest.pth' else torch.load(src/name,map_location='cpu',weights_only=False)
        checkpoint['identity']=identity;torch.save(checkpoint,dst/name)
    (dst/'manifest.json').write_text(json.dumps(identity,indent=2))
    (dst/'status.json').write_text(json.dumps(dict(completed_epoch=c['epoch'],full_training_complete=False)))
    shutil.copy2(src/'epoch_05.json',dst/'epoch_05.json')
    (dst/'migration.json').write_text(json.dumps(dict(reason='ASL float32 numerical fix; same formula and class weighting',
        source_run=str(src),source_checkpoint_sha256=sha(src/'latest.pth'),parent_identity=parent,
        resume_after_epoch=c['epoch'],changed_sources=changed,inactive_config_path_relocations=relocations,
        comparison_note='Continuation after numerical precision change; preserve parent metrics separately'),indent=2))
    print('PREPARED',dst,flush=True)

if __name__=='__main__':main()
