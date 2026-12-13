"""Offline SAM3 region proposals; never automatically promotes masks to visibility labels."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from PIL import Image, ImageDraw, ImageOps
import torch

PROMPTS={'person':'person','head':'head','upper':'upper body clothing','lower':'pants',
         'skirt':'skirt','shoes':'shoes','glasses':'eyeglasses'}
COLORS={'person':(180,180,180),'head':(255,80,80),'upper':(80,230,100),
        'lower':(70,140,255),'skirt':(200,100,240),'shoes':(255,200,40),'glasses':(255,100,220)}


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def strict_load(model,path):
    state=torch.load(path,map_location='cpu',weights_only=True)
    state=state.get('model',state)
    detector={k.replace('detector.','',1):v for k,v in state.items() if k.startswith('detector.')}
    expected=set(model.state_dict())
    extras=set(detector)-expected
    # The image-only builder disables SAM2 interactive feature convolutions.
    allowed='backbone.vision_backbone.sam2_convs.'
    if any(not key.startswith(allowed) for key in extras):
        raise ValueError(f'Unexpected checkpoint keys outside disabled interactive branch: {sorted(extras)}')
    model.load_state_dict({k:v for k,v in detector.items() if k in expected},strict=True)
    model.checkpoint_load_report=dict(loaded_keys=len(expected),ignored_disabled_interactive_keys=sorted(extras))


def overlay(image,arrays,title):
    rgb=np.array(image).astype(float)
    for region,color in COLORS.items():
        if region=='person':continue
        masks=arrays.get(region+'_masks')
        if masks is not None and len(masks):
            mask=np.any(masks.astype(bool),axis=0)
            rgb[mask]=.55*rgb[mask]+.45*np.asarray(color)
    canvas=Image.new('RGB',(440,360),'white')
    for i,img in enumerate((image,Image.fromarray(rgb.clip(0,255).astype(np.uint8)))):
        thumb=ImageOps.contain(img,(216,310));canvas.paste(thumb,(i*220+(220-thumb.width)//2,35))
    draw=ImageDraw.Draw(canvas);draw.text((5,5),title,fill='black')
    draw.text((5,345),'Original | SAM3 proposal - NOT visibility label',fill='black')
    return canvas


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--images',required=True)
    p.add_argument('--weights',required=True);p.add_argument('--repo',required=True);p.add_argument('--output',required=True)
    p.add_argument('--limit',type=int,default=20);p.add_argument('--gpu',type=int,default=0)
    a=p.parse_args();out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    status=out/'status.json'
    with open(f'/tmp/eopar-{os.getuid()}-gpu{a.gpu}.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            from sam3 import model_builder
            from sam3.model.sam3_image_processor import Sam3Processor
            model_builder._load_checkpoint=strict_load
            records=json.loads(Path(a.manifest).read_text())['records'][:a.limit]
            identity=dict(schema='aq.sam3.proposals.v1',origin='segmentation_proposal',
                eligible_for_visibility_loss=False,checkpoint_sha256=sha(a.weights),
                producer_sha256=sha(__file__),source_commit=subprocess.check_output(['git','-C',a.repo,'rev-parse','HEAD'],text=True).strip(),
                manifest_sha256=sha(a.manifest),prompts=PROMPTS,threshold=.5,torch=torch.__version__)
            if (out/'identity.json').exists() and json.loads((out/'identity.json').read_text())!=identity:
                raise ValueError('Proposal identity changed; choose fresh output')
            write(out/'identity.json',identity)
            write(status,dict(state='LOADING',pid=os.getpid(),gpu=a.gpu,total=len(records)))
            model=model_builder.build_sam3_image_model(checkpoint_path=a.weights,load_from_HF=False,device='cuda')
            write(out/'checkpoint_load.json',model.checkpoint_load_report)
            processor=Sam3Processor(model,confidence_threshold=.5)
            started=time.monotonic();panels=[]
            for index,row in enumerate(records):
                if (out/'STOP_AFTER_IMAGE').exists():
                    write(status,dict(state='STOPPED',completed=index,total=len(records),pid=os.getpid()));return
                name=row['source_id'];token=hashlib.sha256(name.encode()).hexdigest()[:24]
                record_path=out/'records'/f'{token}.json'
                if record_path.exists():continue
                path=Path(a.images)/name
                if sha(path)!=row['source_sha256']:raise ValueError('Source image changed')
                with Image.open(path) as im:image=im.convert('RGB')
                arrays={};detections={}
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    state=processor.set_image(image)
                    for region,prompt in PROMPTS.items():
                        prediction=processor.set_text_prompt(prompt=prompt,state=state)
                        scores=prediction['scores'].float().flatten()
                        indices=scores.argsort(descending=True)[:3]
                        masks=prediction['masks'][indices].squeeze(1).cpu().numpy().astype(np.uint8)
                        boxes=prediction['boxes'][indices].float().cpu().numpy()
                        values=scores[indices].cpu().numpy()
                        arrays[region+'_masks']=masks
                        detections[region]=dict(prompt=prompt,boxes=boxes.tolist(),scores=values.tolist(),count=len(values))
                (out/'masks').mkdir(exist_ok=True);(out/'previews').mkdir(exist_ok=True)
                np.savez_compressed(out/'masks'/f'{token}.npz',**arrays)
                preview=overlay(image,arrays,f'{index:04d} {name} ({image.width}x{image.height})')
                preview.save(out/'previews'/f'{token}.jpg',quality=92)
                if index<20:panels.append(preview)
                write(record_path,dict(source_id=name,partition=row['partition'],source_sha256=row['source_sha256'],
                    origin='segmentation_proposal',visibility_state='unreviewed',eligible_for_visibility_loss=False,
                    detections=detections,masks=f'masks/{token}.npz',preview=f'previews/{token}.jpg'))
                write(status,dict(state='RUNNING',pid=os.getpid(),gpu=a.gpu,completed=index+1,total=len(records),
                    seconds=time.monotonic()-started,peak_reserved_bytes=torch.cuda.max_memory_reserved()))
                print(json.dumps(dict(image=index+1,source=name,counts={k:v['count'] for k,v in detections.items()})),flush=True)
                del state,prediction
            for start in range(0,len(panels),8):
                group=panels[start:start+8];sheet=Image.new('RGB',(880,360*((len(group)+1)//2)),'white')
                for j,panel in enumerate(group):sheet.paste(panel,((j%2)*440,(j//2)*360))
                sheet.save(out/f'contact_{start//8:02d}.jpg',quality=92)
            write(status,dict(state='PROPOSALS_COMPLETE_AWAITING_VISUAL_REVIEW',pid=os.getpid(),gpu=a.gpu,
                completed=len(records),seconds=time.monotonic()-started,eligible_for_visibility_loss=False,
                peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        except Exception as e:
            write(status,dict(state='FAILED',pid=os.getpid(),gpu=a.gpu,error=repr(e)));raise

if __name__=='__main__':main()
