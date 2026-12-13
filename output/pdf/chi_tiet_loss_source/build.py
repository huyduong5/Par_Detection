from pathlib import Path
import re,subprocess,os
import pypandoc
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor,white

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
SRC=ROOT/'docs/bao_cao_chi_tiet_kien_truc_va_loss_PAR_EOPAR.md';OUT=HERE.parent/'bao_cao_chi_tiet_kien_truc_va_loss_PAR_EOPAR.pdf'
FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
pdfmetrics.registerFont(TTFont('DV',FONT))
# Render the one Mermaid diagram as vector PDF for consistent offline conversion.
c=canvas.Canvas(str(HERE/'architecture.pdf'),pagesize=(690,395));c.setFont('DV',10)
nodes={'I':(10,330,190,43,'Ảnh RGB'),'T':(10,210,190,55,'Tên thuộc tính + soft prompt'),'V':(240,330,210,43,'VMamba + pooling + projection'),'M':(240,210,210,55,'Mamba text encoder'),'DT':(480,210,190,55,'diff_features theo thuộc tính'),'SA':(240,130,210,43,'Spatial cross-attention'),'AQ':(480,130,190,43,'Attribute Query Decoder'),'Q':(480,67,190,43,'query_feats B × 57 × 768'),'AH':(240,5,210,43,'Classification head → logits'),'VH':(480,5,190,43,'Visibility head → sigmoid'),'MS':(10,130,190,43,'MS: token stage trung gian')}
def node(key):
 x,y,w,h,label=nodes[key];c.setFillColor(HexColor('#edf5fa'));c.setStrokeColor(HexColor('#a8c5d9'));c.roundRect(x,y,w,h,5,fill=1);c.setFillColor(HexColor('#123654'));c.setFont('DV',9)
 words=label.split();lines=['']
 for word in words:
  if pdfmetrics.stringWidth((lines[-1]+' '+word).strip(),'DV',9)>w-14:lines.append(word)
  else:lines[-1]=(lines[-1]+' '+word).strip()
 for i,line in enumerate(lines):c.drawCentredString(x+w/2,y+h/2+(len(lines)-1)*6-i*12-3,line)
def arrow(points,dash=False):
 c.saveState();c.setStrokeColor(HexColor('#147eae'));c.setLineWidth(.9)
 if dash:c.setDash(3,2)
 for a,b in zip(points,points[1:]):c.line(*a,*b)
 c.restoreState();x,y=points[-1];px,py=points[-2];import math
 a=math.atan2(y-py,x-px);c.line(x,y,x-5*math.cos(a-.5),y-5*math.sin(a-.5));c.line(x,y,x-5*math.cos(a+.5),y-5*math.sin(a+.5))
for k in nodes:node(k)
for p in [[(200,351),(240,351)],[(200,237),(240,237)],[(450,237),(480,237)],[(345,330),(345,173)],[(575,210),(575,193),(345,193),(345,173)],[(450,151),(480,151)],[(575,210),(575,173)],[(575,130),(575,110)],[(550,67),(550,56),(345,56),(345,48)],[(575,67),(575,48)]]:arrow(p)
arrow([(270,330),(225,330),(225,181),(105,181),(105,173)],True);arrow([(200,151),(215,151),(215,120),(465,120),(465,151),(480,151)],True)
c.save()
text=SRC.read_text();text=re.sub(r'```mermaid\n.*?```','![Kiến trúc baseline attribute-query; MS là nhánh tùy chọn.](architecture.pdf){width=100%}',text,flags=re.S)
text=text.replace('<div style="page-break-after: always;"></div>','\\newpage\n')
text=re.sub(r'<a id="([^"]+)"></a>\n## ([^\n]+)',lambda m:'## '+m.group(2)+' {#'+m.group(1)+'}',text)
text=text.replace('## Mục lục','\\newpage\n\n## Mục lục')
text=text.replace('## Trang 01/20','\\newpage\n\n## Trang 01/20')
# Source paths are local audit links, rendered as concise labels in a portable PDF.
text=re.sub(r'\]\((/[^)]+)\)',lambda m:']('+Path(m.group(1)).as_uri()+')',text)
(HERE/'prepared.md').write_text(text)
header=r'''
\usepackage{fvextra}
\usepackage{xurl}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{microtype}
\definecolor{PARnavy}{HTML}{123654}
\definecolor{PARblue}{HTML}{147EAE}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\sffamily PAR / EOPAR: Kiến trúc và hàm mất mát}
\fancyhead[R]{\small 03/11/2026}
\fancyfoot[C]{\small\thepage}
\setlength{\headheight}{15pt}
\setlength{\emergencystretch}{3em}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{4pt}
\renewcommand{\arraystretch}{1.15}
\titleformat{\section}{\Large\sffamily\bfseries\color{PARnavy}}{}{0em}{}
\titleformat{\subsection}{\large\sffamily\bfseries\color{PARnavy}}{}{0em}{}
\titleformat{\subsubsection}{\normalsize\sffamily\bfseries\color{PARnavy}}{}{0em}{}
\DefineVerbatimEnvironment{Highlighting}{Verbatim}{breaklines,commandchars=\\\{\},fontsize=\footnotesize}
\DefineVerbatimEnvironment{verbatim}{Verbatim}{breaklines,breakanywhere,fontsize=\footnotesize}
\AtBeginDocument{\hypersetup{colorlinks=true,urlcolor=PARblue,linkcolor=PARnavy,pdftitle={Kiến trúc và hàm mất mát PAR / EOPAR}}}
'''
(HERE/'header.tex').write_text(header)
args=[pypandoc.get_pandoc_path(),str(HERE/'prepared.md'),'--from=markdown+tex_math_dollars+raw_tex+raw_html','--standalone','--pdf-engine=xelatex','--resource-path='+str(HERE),'--include-in-header='+str(HERE/'header.tex'),'--variable=mainfont:Liberation Serif','--variable=sansfont:DejaVu Sans','--variable=monofont:Liberation Mono','--variable=fontsize:11pt','--variable=papersize:a4','--variable=geometry:top=23mm,bottom=22mm,left=21mm,right=21mm','--variable=linestretch:1.08','--metadata=lang:vi-VN','--syntax-highlighting=none','--output='+str(OUT)]
subprocess.run(args,cwd=HERE,check=True)
print(OUT)
