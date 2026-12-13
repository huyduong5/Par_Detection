"""Official SDK RTMPose inference: suggestions only; cannot generate geometry labels."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import onnxruntime as ort
from PIL import Image


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--tools',type=Path,required=True)
    p.add_argument('--cohort',type=Path,required=True)
    a=p.parse_args()
    output=a.cohort/'pose_suggestions.json'
    if output.exists(): raise FileExistsError('Do not replace pose suggestions in a review pack')
    lock=json.loads((a.tools/'pose_lock.json').read_text())
    for file,expected in lock['files'].items():
        if digest(file)!=expected: raise ValueError('Pose runtime hash changed: '+file)
    spec=importlib.util.spec_from_file_location('official_rtmpose',a.tools/'official_onnx.py')
    official=importlib.util.module_from_spec(spec);spec.loader.exec_module(official)
    options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
    model=a.tools/'rtmpose-ort/rtmpose-m/end2end.onnx'
    session=ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    shape=session.get_inputs()[0].shape
    if shape != [1,3,256,192]: raise ValueError('Unexpected RTMPose input size')
    manifest_path=a.cohort/'viewer_manifest.json'
    manifest=json.loads(manifest_path.read_text());records=[];start=time.monotonic()
    for i,row in enumerate(manifest['images']):
        preview=a.cohort/row['preview_path']
        if digest(preview)!=row['preview_sha256']:raise ValueError('Preview hash changed')
        with Image.open(preview) as im:
            rgb=np.asarray(im.convert('RGB'))
        # SDK pipeline.json says to_rgb=true. Pass RGB explicitly to the official
        # normalize/affine helper (its standalone cv2 demo otherwise reads BGR).
        tensor,center,scale=official.preprocess(rgb,(192,256))
        outputs=session.run(None,{session.get_inputs()[0].name:tensor.transpose(2,0,1)[None].astype(np.float32)})
        points,scores=official.postprocess(outputs,(192,256),center,scale)
        keypoints=np.concatenate([np.asarray(points).reshape(17,2),np.asarray(scores).reshape(17,1)],axis=1)
        if not np.isfinite(keypoints).all():raise ValueError('Nonfinite pose prediction')
        records.append(dict(image_id=row['image_id'],source_sha256=row['source_sha256'],
                            preview_sha256=row['preview_sha256'],keypoints=keypoints.tolist()))
        if i%100==0:print('pose',i+1,'/',len(manifest['images']),flush=True)
    payload=dict(state='SUGGESTIONS_ONLY_NOT_LABELS',schema='eopar.pose_suggestions.v1',
                 manifest_sha256=digest(manifest_path),pose_lock_sha256=digest(a.tools/'pose_lock.json'),
                 model=lock['model'],model_sha256=digest(model),upstream_commit=lock['upstream_commit'],
                 preprocessing='RGB, SDK affine full crop bbox with padding=1.25, RGB mean/std',
                 provider=session.get_providers(),seconds=time.monotonic()-start,records=records)
    temp=output.with_suffix('.tmp');temp.write_text(json.dumps(payload,indent=2));temp.replace(output)
    print('COMPLETE',len(records),'suggestions; no labels generated',flush=True)


if __name__=='__main__': main()
