"""Prepare train/validation band review only. Never certifies anatomy automatically."""
import argparse,csv,hashlib,json,pickle
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
p=argparse.ArgumentParser();p.add_argument('--project',required=True);p.add_argument('--output',required=True);p.add_argument('--per-split',type=int,default=32);a=p.parse_args()
root=Path(a.project);out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
metadata=root/'MSP60k/SUBMIT/dataset_random.pkl'
with metadata.open('rb') as f:d=pickle.load(f)
rng=np.random.default_rng(42);records=[];bands=[('head',0.,.18),('upper',.18,.55),('lower',.55,.85),('shoes',.85,1.)]
try:font=ImageFont.truetype('DejaVuSans.ttf',12)
except OSError:font=ImageFont.load_default()
for split in ['train','val']:
 indices=d.partition[split];indices=indices[0] if isinstance(indices,list) else indices;indices=np.asarray(indices).reshape(-1).copy();rng.shuffle(indices);selected=[]
 for idx in indices:
  name=str(d.image_name[idx]);path=root/'MSP60k/SUBMIT/images'/name
  with Image.open(path) as im:
   if im.height<140:continue
   rgb=im.convert('RGB');w,h=rgb.size
  row=dict(image_id=name,split=split,width=w,height=h,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),source_path=str(path),bands={r:[0,int(h*lo),w,max(int(h*lo)+1,int(h*hi))] for r,lo,hi in bands})
  selected.append(row);records.append(row)
  if len(selected)==a.per_split:break
 for page in range((len(selected)+15)//16):
  canvas=Image.new('RGB',(1000,1440),'white');draw=ImageDraw.Draw(canvas)
  for k,row in enumerate(selected[page*16:page*16+16]):
   with Image.open(row['source_path']) as im:im=im.convert('RGB')
   native=ImageDraw.Draw(im)
   for region,box in row['bands'].items():
    native.line([(0,box[1]),(im.width-1,box[1])],fill=(255,40,40),width=2)
   im.thumbnail((240,312));x=(k%4)*250;y=(k//4)*360;canvas.paste(im,(x+(250-im.width)//2,y+22))
   draw.text((x+4,y+3),row['image_id'][:32],font=font,fill='black')
   draw.text((x+4,y+336),f"{row['width']}x{row['height']} | head/upper/lower/shoes",font=font,fill='black')
  canvas.save(out/f'{split}_{page:02d}.png')
with (out/'review.csv').open('w',newline='') as f:
 fields=['image_id','split','head_valid','upper_valid','lower_valid','shoes_valid','reviewer','notes'];w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for row in records:w.writerow(dict(image_id=row['image_id'],split=row['split']))
(out/'manifest.json').write_text(json.dumps(dict(state='UNREVIEWED_NOT_FOR_TRAINING',seed=42,pkl_sha256=hashlib.sha256(metadata.read_bytes()).hexdigest(),images=records),indent=2))
(out/'README.md').write_text('# Geometry review pack\n\n32 train + 32 validation images, seed 42. No test images and no model predictions. Red lines show exact native-image fixed band boundaries. This is an unreviewed screening pack, not an approved geometry_manifest.\n\nReview each region against the actual fixed coordinates in manifest.json, not just body-part presence. Mark Y only if all relevant attribute evidence is safely represented by that band; N if invalid, U if uncertain. Record reviewer and notes. Crop, bent/seated pose, missing feet and ambiguous boundaries must not be silently marked valid. Never treat image height/aspect ratio as verification.\n\nDo not open a training gate from blank or automatically generated labels. Unknown regions remain excluded. A small screening pack does not establish sufficient training coverage or replace independently annotated natural-observability data.\n')
print('Prepared',len(records),'UNREVIEWED images; no training authorization issued.')
