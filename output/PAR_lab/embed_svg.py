"""Keep PNG fallbacks and attach the corresponding vector formula via Office SVG extensions."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
import sys, re
p=Path(sys.argv[1])
NS={'p':'http://schemas.openxmlformats.org/presentationml/2006/main','a':'http://schemas.openxmlformats.org/drawingml/2006/main','r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships','asvg':'http://schemas.microsoft.com/office/drawing/2016/SVG/main'}
for key,value in NS.items():
    ET.register_namespace(key,value)
rels='http://schemas.openxmlformats.org/package/2006/relationships'
ct='http://schemas.openxmlformats.org/package/2006/content-types'
def q(k,s): return '{'+NS[k]+'}'+s
with ZipFile(p) as z:
    files={k:z.read(k) for k in z.namelist()}
for name in list(files):
    if not (name.startswith('ppt/slides/slide') and name.endswith('.xml')): continue
    xml=files[name].decode('utf-8')
    relfile='ppt/slides/_rels/'+Path(name).name+'.rels'
    relxml=files[relfile].decode('utf-8')
    for idx, match in enumerate(list(re.finditer(r'<p:pic>.*?</p:pic>',xml,re.S))):
        pic=match.group()
        label=re.search(r'descr="(eq_[a-z]+)"',pic)
        if not label: continue
        n=label[1]
        source=p.parent/'assets'/(n+'.svg')
        files['ppt/media/'+source.name]=source.read_bytes()
        rid='rIdEq'+str(idx)
        rel=f'<Relationship Id="{rid}" Type="{NS["r"]}/image" Target="../media/{source.name}"/>'
        relxml=relxml.replace('</Relationships>',rel+'</Relationships>')
        ext=f'<a:extLst><a:ext uri="{{96DAC541-7B7A-43D3-8B79-37D633B846F1}}"><asvg:svgBlip xmlns:asvg="{NS["asvg"]}" r:embed="{rid}"/></a:ext></a:extLst>'
        pattern=r'(<a:blip\b[^>]*?)(?:/>|>(.*?)</a:blip>)'
        newpic,nsub=re.subn(pattern,lambda m:m[1]+'>'+(m[2] or '')+ext+'</a:blip>',pic,count=1,flags=re.S)
        assert nsub==1
        xml=xml.replace(pic,newpic,1)
    files[name]=xml.encode()
    files[relfile]=relxml.encode()
types=files['[Content_Types].xml'].decode()
if 'Extension="svg"' not in types:
    types=types.replace('</Types>','<Default Extension="svg" ContentType="image/svg+xml"/></Types>')
files['[Content_Types].xml']=types.encode()
temp=p.with_suffix('.part')
with ZipFile(temp,'w',ZIP_DEFLATED) as z:
    for k,v in files.items():z.writestr(k,v)
temp.replace(p)
