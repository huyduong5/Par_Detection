import fs from 'node:fs/promises';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const p=Presentation.create({slideSize:{width:1600,height:900}});
const ink='#142D41',muted='#486274',line='#CBD7E0',white='#FFFFFF';
const C={v:['#E7F1FE','#2267AB'],t:['#E5F7F1','#117968'],g:['#FFF0DC','#AC510D'],
         l:['#F2EAF9','#7346A2'],n:['#F1F5F8','#4E6374']};
const no={fill:'none',width:0};
const font='Liberation Sans';
const sources='Code: eopar/models/backbone.py; aq_visibility/model/multiscale.py; experiments/par_robustness_paper/model.py; experiments/par_robustness_paper/pilot.py. Layout reference: https://github.com/ChenLiu-1996/figures4papers.';
function shape(s,name,x,y,w,h,fill='none',stroke='none',geom='rect'){
 return s.shapes.add({name,geometry:geom,position:{left:x,top:y,width:w,height:h},fill,line:stroke==='none'?no:{fill:stroke,width:1.6,style:'solid'}});
}
function label(s,text,x,y,w,h,opt={}){
 const q=shape(s,text.slice(0,65),x,y,w,h,'none','none','textbox');
 q.text=text;q.text.style={typeface:font,fontSize:opt.size??21,color:opt.color??ink,bold:opt.bold??false,
 alignment:opt.align??'left',verticalAlignment:opt.valign??'middle',insets:{left:0,right:0,top:0,bottom:0}};return q;
}
function block(s,text,x,y,w,h,k='n',size=20){
 const [fill,stroke]=C[k];
 const q=shape(s,text.replaceAll('\n',' / '),x,y,w,h,fill,stroke);
 q.text=text;q.text.style={typeface:font,fontSize:size,color:ink,bold:true,alignment:'center',
 verticalAlignment:'middle',insets:{left:7,right:7,top:4,bottom:4}};return q;
}
function arrow(s,a,b,k='n',from='right',to='left',dashed=false,kind='straight'){
 return s.shapes.connect(a,b,{kind,fromSide:from,toSide:to,line:{fill:C[k][1],width:2.3,style:dashed?'dashed':'solid'},
 tail:{type:'triangle',width:'sm',length:'sm'}});
}
function joint(s,n,x,y){return shape(s,n,x-.5,y-.5,1,1);}
function segment(s,a,b,k='n',from='right',to='left',dashed=false){
 return s.shapes.connect(a,b,{kind:'straight',fromSide:from,toSide:to,line:{fill:C[k][1],width:2.3,style:dashed?'dashed':'solid'}});
}
function rule(s,y){shape(s,'Section rule',55,y,1490,1,line);}
function panel(s,name,x,y,w=650){label(s,name,x,y,w,31,{size:21,bold:true,color:muted});}
function slide(title,subtitle,num,notes){
 const s=p.slides.add();s.background.fill=white;
 shape(s,'Title accent',55,38,43,5,C.v[1]);
 label(s,title,55,53,1490,54,{size:43,bold:true});
 label(s,subtitle,57,112,1486,35,{size:22,color:muted});
 rule(s,845);label(s,'CD-PAR  /  ATTRIBUTE RECOGNITION UNDER IMAGE DEGRADATION',56,852,1400,35,{size:15,color:muted});
 label(s,String(num).padStart(2,'0'),1485,852,60,35,{size:15,color:muted,align:'right'});
 s.speakerNotes.text=notes+'\n\n'+sources;return s;
}
const assets='experiments/par_publication_report/outputs/v1/cases';
async function photo(s,tag,x,y,w,h){
 const f=`${assets}/case_01_resolution__${tag}.png`;
 s.images.add({blob:new Uint8Array(await fs.readFile(f)),contentType:'image/png',alt:`MSP60K paired crop: ${tag}`,fit:'contain',
 position:{left:x,top:y,width:w,height:h}});
}
let s=slide('P1 architecture','An image-conditioned prior controls attention to fine visual tokens for each attribute.',1,
 'MSP60K: A = 57. Các shape minh họa preset 448 px, D = 768. VMamba và Mamba text dùng backbone frozen. Hình thể hiện đường tạo logits AQ. Cross-Mamba là nhánh legacy được tính trong forward hiện tại, đầu ra không nối tới logits AQ. P1 đang chạy pilot seed 42 trên GPU 1 tại lúc kiểm tra 18/11/2026, batch 8. Crop từ gallery MSP60K nội bộ, cần xác nhận quyền công bố lại. Text difference là embedding thuộc tính trừ embedding style. Gate dùng learned query nguyên gốc, không dùng query sau khi cộng text.');
panel(s,'(a)  Visual backbone and tokens',57,161);
await photo(s,'clean',61,207,112,170);
label(s,'RGB crop',61,382,112,30,{size:17,align:'center'});
const pre=block(s,'Preprocess\n448 × 448',193,240,145,82,'v',19);
const vision=block(s,'VMamba\nfrozen',367,240,142,82,'v',20);
arrow(s,joint(s,'Image output',173,281),pre,'v');arrow(s,pre,vision,'v');
const spatial=block(s,'Spatial cross-attn\n32 main tokens\n[B,32,768]',560,189,220,102,'v',19);
const fine=block(s,'Stage 1 → tokenizer\n16 × 8 fine tokens\n[B,128,768]',560,322,220,103,'v',19);
arrow(s,vision,spatial,'v','right','left',false,'elbow');
arrow(s,vision,fine,'v','right','left',false,'elbow');
const concat=block(s,'Concat + scale IDs\nmain → fine\n[B,160,768]',825,240,190,88,'v',18);
arrow(s,spatial,concat,'v','right','left',false,'elbow');arrow(s,fine,concat,'v','right','left',false,'elbow');
const dec=block(s,'Query decoder\n2 attention blocks',1104,240,213,88,'v',22);
const out=block(s,'Shared head\nlogits [B,A]\n→ sigmoid',1361,240,180,88,'v',19);
arrow(s,concat,dec,'v');arrow(s,dec,out,'v');
rule(s,450);panel(s,'(b)  Attribute text and query initialization',57,463);
const attrs=block(s,'Attribute names\n+ soft prompt',61,510,204,69,'t',20);
const txt=block(s,'Mamba text\nfrozen backbone',301,510,192,69,'t',20);
const diff=block(s,'Attribute − style\n[B,A,768]',560,510,220,69,'t',20);
arrow(s,attrs,txt,'t');arrow(s,txt,diff,'t');
const spatialJoint=joint(s,'Route to spatial attention',537,240);
const textTurn=joint(s,'Text branch corner',537,544);
segment(s,diff,textTurn,'t','left','right');segment(s,textTurn,spatialJoint,'t','top','bottom');
arrow(s,spatialJoint,spatial,'t');
const init=block(s,'Query initialization\nq₀ + text difference',1104,510,213,69,'t',19);
arrow(s,diff,init,'t');arrow(s,init,dec,'t','top','bottom');
rule(s,613);panel(s,'(c)  Image-conditioned gate',57,624);
const input=block(s,'Preprocessed RGB',61,688,204,68,'v',19);
const stat=block(s,'Image statistics\n4 scalars [B,4]',301,688,192,68,'g',19);
const q0=block(s,'Learned query q₀\n[A,768]',560,675,220,54,'t',19);
const gate=block(s,'Attribute gate\nlog g [B,A]',825,688,190,68,'g',20);
arrow(s,input,stat,'v');
const turn1=joint(s,'Statistics route left',519,769),turn2=joint(s,'Statistics route right',803,769);
segment(s,stat,turn1,'g','right','left',false);segment(s,turn1,turn2,'g');
arrow(s,turn2,gate,'g','right','left',false,'elbow');
arrow(s,q0,gate,'g','right','left',false,'elbow');
const priorLabel=block(s,'Fine-token log prior\ninside each block',1104,688,213,68,'g',19);
arrow(s,gate,priorLabel,'g');
const gp=joint(s,'Gate route bottom',1337,721),gt=joint(s,'Gate route top',1337,352);
segment(s,priorLabel,gp,'g');segment(s,gp,gt,'g','top','bottom');
arrow(s,gt,dec,'g','left','right',false,'elbow');
label(s,'MSP60K preset: A = 57   ·   B = batch size   ·   D = 768',61,795,1400,26,{size:17,color:muted});

s=slide('Attribute-conditioned attention','The prior rescales fine-token attention mass inside a joint softmax.',2,
 'Điểm gate s = w_attrᵀq₀ + b + q₀ᵀW_qualityφ(x). φ gồm độ lệch chuẩn ảnh, năng lượng residual sau lọc trung bình 5×5 và trung bình trị tuyệt đối sai phân theo hai trục của ảnh làm trơn. Gate broadcast qua các head và mọi vị trí token chi tiết của cùng ảnh, thuộc tính. Cả hai block dùng cùng log prior. Phần K và V giữ nguyên giá trị; bias tác động trước một softmax chung. Bản triển khai log-sigmoid dùng float32 trước khi ép về dtype của attention logits.');
panel(s,'(a)  Query and key projections',58,175);
const qq=block(s,'Current query qℓ\nLN → Q projection',60,235,245,83,'t',21);
const tt=block(s,'Main + fine tokens\nLN → K projection',60,350,245,83,'v',21);
const raw=block(s,'Scaled QKᵀ\nper attention head',346,292,230,83,'v',22);
arrow(s,qq,raw,'t','right','left',false,'elbow');
arrow(s,tt,raw,'v','right','left',false,'elbow');
panel(s,'(b)  Score bias before softmax',634,175);
const main=block(s,'Main logits\n32 positions · bias 0',633,229,250,75,'v',20);
const fin=block(s,'Fine logits + log g\n128 positions',633,360,250,75,'g',22);
arrow(s,raw,main,'v','right','left',false,'elbow');arrow(s,raw,fin,'v','right','left',false,'elbow');
const soft=block(s,'Joint softmax\n160 positions',951,292,216,83,'v',22);
arrow(s,main,soft,'v','right','left',false,'elbow');arrow(s,fin,soft,'g','right','left',false,'elbow');
const value=block(s,'Tokens → LN → V projection',1241,192,295,55,'v',19);
const weighted=block(s,'Weights × V\n→ output projection',1241,292,295,83,'v',22);
arrow(s,soft,weighted,'v');arrow(s,value,weighted,'v','bottom','top');
const res=block(s,'Residual + FFN\nquery qℓ₊₁ [B,A,D]',1241,474,295,74,'n',20);
arrow(s,weighted,res,'n','bottom','top');
const gp2=block(s,'Learned q₀ + projected φ(x) → s\ng = σ(s) · log g [B,A]',633,515,250,94,'g',18);
arrow(s,gp2,fin,'g','top','bottom');
rule(s,656);label(s,'Gate scope',57,679,280,34,{size:23,color:C.g[1],bold:true});
label(s,'One gate per image and attribute, shared across attention heads and fine-token positions.',57,728,1480,45,{size:23});
label(s,'The same prior is applied in both decoder blocks.',57,781,1480,28,{size:18,color:muted});

s=slide('Paired training and single-image inference','The same P1 weights process both views during training.',3,
 'Hai view dùng cùng flip/brightness của ảnh tham chiếu trước down/up. Mức bicubic chọn trong {2,4,8} cho paired variants. Cả hai view tham gia weighted BCE + ASL. Stop-gradient chỉ trên teacher của KL, không chặn gradient từ classification clean. Trọng số KL 0.1. Inference dùng một crop và thống kê lấy từ chính crop đó. Crop ví dụ từ MSP60K, quyền công bố lại cần xác nhận.');
panel(s,'(a)  Training',57,166);
await photo(s,'clean',58,220,98,150);
await photo(s,'x4',58,394,98,150);
label(s,'Reference',55,367,104,25,{size:16,align:'center'});
label(s,'Down/up ×4',50,548,115,25,{size:16,align:'center'});
const ref=block(s,'Reference view\nshared flip / brightness',192,255,240,74,'v',19);
const deg=block(s,'Degraded view\nbicubic down/up',192,429,240,74,'v',19);
arrow(s,joint(s,'Reference image endpoint',156,292),ref,'v');
arrow(s,joint(s,'Degraded image endpoint',156,466),deg,'v');
const net1=block(s,'P1 · shared weights',489,255,218,74,'v',21);
const net2=block(s,'P1 · shared weights',489,429,218,74,'v',21);
arrow(s,ref,net1,'v');arrow(s,deg,net2,'v');
label(s,'Same θ',538,372,120,31,{size:18,color:muted,align:'center'});
const z1=block(s,'Reference logits',759,255,185,74,'v',19);
const z2=block(s,'Degraded logits',759,429,185,74,'v',19);
arrow(s,net1,z1,'v');arrow(s,net2,z2,'v');
const cls1=block(s,'WBCE + ASL\nlabel y',999,220,200,66,'l',18);
const cls2=block(s,'WBCE + ASL\nlabel y',999,493,200,66,'l',18);
const kl=block(s,'Bernoulli KL\nreference → degraded',999,355,200,72,'l',19);
arrow(s,z1,cls1,'l','right','left',true,'elbow');arrow(s,z2,cls2,'l','right','left',true,'elbow');
arrow(s,z1,kl,'l','right','top',true,'elbow');arrow(s,z2,kl,'l','right','bottom',true,'elbow');
label(s,'stop-grad',954,306,145,29,{size:16,bold:true,color:C.l[1]});
const loss=block(s,'Training objective\n(Lcls,ref + Lcls,deg) / 2\n+ 0.1 LKL',1252,344,284,104,'l',20);
arrow(s,kl,loss,'l','right','left',true);arrow(s,cls1,loss,'l','right','top',true,'elbow');arrow(s,cls2,loss,'l','right','bottom',true,'elbow');
rule(s,606);panel(s,'(b)  Inference',57,625);
const inf=[block(s,'One RGB crop',60,697,229,70,'v',22),block(s,'Preprocess',356,697,247,70,'v',22),
 block(s,'P1 with current-image gate',675,697,331,70,'g',20),block(s,'Attribute probabilities [B,A]',1089,697,447,70,'v',22)];
for(let i=0;i<3;i++)arrow(s,inf[i],inf[i+1],i===1?'g':'v');

s=slide('Baselines and ablations','The paired controls isolate consistency and image conditioning.',4,
 'B0/B1/B1_pair/B2/P0/P1 đều dùng C3_MS. Hàng C3/C3_MS phía trên minh họa khác biệt kiến trúc token. B0 chỉ dùng ảnh tham chiếu. B1 chọn một view ở scale {1,2,4,8}. B1_pair và B2 dùng cùng cặp và số forward, khác hệ số KL. P0 dùng vector chất lượng toàn 1. P1 dùng thống kê ảnh, cùng các ma trận và số tham số với P0. Bảng ghi số forward per training sample; inference của tất cả biến thể dùng một view.');
const cs=block(s,'C3',60,178,145,57,'v',22);
const cm=block(s,'C3_MS',822,178,145,57,'v',22);
const coarse=block(s,'32 main tokens',260,178,450,57,'v',20);
const both=block(s,'32 main + 128 fine tokens',1022,178,510,57,'v',20);
arrow(s,cs,coarse,'v');arrow(s,cm,both,'v');
const values=[
 ['Variant','Forwards','Training views','Bernoulli KL','Fine-token gate'],
 ['B0','1','Reference','—','—'],
 ['B1','1','Single view, scale {1,2,4,8}','—','—'],
 ['B1_pair','2','Reference + degraded','0','—'],
 ['B2','2','Reference + degraded','0.1','—'],
 ['P0','2','Reference + degraded','0.1','Static quality vector'],
 ['P1','2','Reference + degraded','0.1','Image statistics']
];
const table=s.tables.add({rows:7,columns:5,left:60,top:281,width:1472,height:406,
 columnWidths:[192,182,430,242,426],values});
table.borders.assign({style:'solid',fill:'#CAD7DF',width:1});
for(let i=0;i<7;i++)for(let j=0;j<5;j++){
 const cell=table.getCell(i,j);
 cell.fill=i===0?ink:i>=5?'#FFF0DC':i>=3?'#F2EAF9':i%2===1?'#F4F7FA':white;
 cell.text.style={typeface:font,color:i===0?white:ink,bold:i===0||j===0,fontSize:22};
}
label(s,'B1_pair → B2',61,708,294,36,{size:23,bold:true,color:C.l[1]});
label(s,'Same paired views. Adds consistency.',348,708,1180,36,{size:22});
label(s,'P0 → P1',61,761,294,36,{size:23,bold:true,color:C.g[1]});
label(s,'Same gate parameters. Replaces the constant with image statistics.',348,761,1180,36,{size:22});
await (await PresentationFile.exportPptx(p)).save('tmp/cd-par-architecture/draft.pptx');
