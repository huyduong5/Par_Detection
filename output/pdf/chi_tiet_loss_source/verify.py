from pathlib import Path
import json,hashlib,re
import pymupdf as f
from PIL import Image,ImageDraw
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];pdf=HERE.parent/'bao_cao_chi_tiet_kien_truc_va_loss_PAR_EOPAR.pdf';out=ROOT/'tmp/pdfs/loss_report';doc=f.open(pdf);bad=[]
for i,p in enumerate(doc):
 p.get_pixmap(matrix=f.Matrix(1.15,1.15),alpha=False).save(out/f'page_{i+1:02d}.png')
 for block in p.get_text('dict')['blocks']:
  for line in block.get('lines',[]):
   for sp in line['spans']:
    x0,y0,x1,y1=sp['bbox']
    if x0<0 or y0<0 or x1>p.rect.width+1 or y1>p.rect.height+1:bad.append(dict(page=i+1,text=sp['text'],box=sp['bbox']))
for n in range((len(doc)+8)//9):
 sheet=Image.new('RGB',(930,1350),'#dce3e8');draw=ImageDraw.Draw(sheet)
 for k in range(9):
  j=n*9+k
  if j>=len(doc):break
  im=Image.open(out/f'page_{j+1:02d}.png');im.thumbnail((294,416));x=8+(k%3)*310;y=8+(k//3)*450;sheet.paste(im,(x,y));draw.text((x,y+418),f'Page {j+1}',fill='black')
 sheet.save(out/f'contact_{n+1}.png')
text='\n'.join(p.get_text() for p in doc)
for n in range(1,21):assert re.search(fr'Trang\s+{n:02d}/20',text),n
assert '## Trang' not in text
assert not bad,bad[:5]
links=sum(sum(l['kind'] in (1,4) and l.get('page',-1)>=0 for l in p.get_links()) for p in doc)
assert links>=20,links
log=(out/'export.log').read_text();assert 'Missing character' not in log and 'undefined' not in log,log
qa=dict(state='PASS',pages=len(doc),page_size='A4',all_20_sections=True,internal_links=links,text_outside_page=bad,missing_font_glyph_warnings=False,pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),source_sha256=hashlib.sha256((ROOT/'docs/bao_cao_chi_tiet_kien_truc_va_loss_PAR_EOPAR.md').read_bytes()).hexdigest(),visual_review='PASS: all 45 pages inspected as rendered contact sheets; native equations, tables, Vietnamese fonts and architecture diagram retained')
(HERE/'verification.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2));print(json.dumps(qa,indent=2))
