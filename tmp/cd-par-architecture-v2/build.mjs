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
function stack(s,text,x,y,w,h,k='v',size=20){
 for(let j=2;j>0;j--) shape(s,'Token stack layer '+j,x+6*j,y-5*j,w,h,C[k][0],C[k][1]);
 return block(s,text,x,y,w,h,k,size);
}
function route(s,a,b,points,k,from='right',to='left',dashed=false){
 let prev=a, side=from;
 for(const [i,[x,y]] of points.entries()){
  const pt=joint(s,'Route '+i,x,y);
  segment(s,prev,pt,k,side,'left',dashed);
  prev=pt;side='right';
 }
 arrow(s,prev,b,k,side,to,dashed);
}
let s=slide('P1 architecture','Pedestrian attribute recognition under image degradation',1,
 'P1 đang chạy pilot seed 42 ở batch 8 (kiểm tra trên server 18/11/2026). Hình thể hiện đường tạo logits AQ. Cross-Mamba là nhánh legacy được tính trong forward, đầu ra không tham gia logits AQ. A = 57, D = 768 cho cấu hình MSP60K. Hai dãy token thị giác được ghép theo thứ tự chính rồi chi tiết, kèm embedding tỉ lệ. Biểu diễn text thuộc tính trừ style cấp cho spatial cross-attention và khởi tạo query. Gate nhận learned q₀ trước khi cộng text. Cả hai view train dùng cùng trọng số. WBCE và ASL vẫn nhận gradient từ nhánh tham chiếu. Stop-gradient chỉ áp dụng với teacher trong KL. Crop MSP60K nội bộ, case_01_resolution; quyền công bố lại cần xác nhận. Bố cục tham khảo cross_mambapar_architecture.jpg.');
for(const [name,x,w] of [['Inputs',55,270],['Encoders and token groups',365,400],['Query decoder',994,223],['Prediction',1254,290]]){
 label(s,name,x,168,w,31,{size:21,bold:true,color:muted});
 shape(s,name+' rule',x,208,w,1,line);
}
await photo(s,'clean',57,226,100,153);
label(s,'RGB crop',55,383,105,27,{size:17,align:'center'});
const pre=block(s,'Preprocess\n448 × 448',183,281,143,68,'v',19);
const enc=block(s,'VMamba\nfrozen',365,281,153,68,'v',21);
arrow(s,joint(s,'RGB image endpoint',157,315),pre,'v');arrow(s,pre,enc,'v');
const mainStack=stack(s,'Spatial cross-attn\n32 main tokens',565,245,178,77,'v',18);
const fine=stack(s,'Stage 1 tokenizer\n128 fine tokens',565,365,178,76,'v',18);
route(s,enc,mainStack,[[540,315],[540,283]],'v');
route(s,enc,fine,[[540,315],[540,403]],'v');
const merge=block(s,'Concatenate\nmain → fine\n[B,160,D]',790,284,151,82,'v',18);
route(s,mainStack,merge,[[765,283],[765,325]],'v');
route(s,fine,merge,[[765,403],[765,325]],'v');
const dec=block(s,'Attribute queries\nCross-attn + FFN ×2',994,284,218,82,'v',22);
arrow(s,merge,dec,'v');
const classifier=block(s,'Shared classifier\nlogits [B,A]',1254,284,143,82,'v',18);
const output=block(s,'Sigmoid\np [B,A]',1434,284,111,82,'v',17);
arrow(s,dec,classifier,'v');arrow(s,classifier,output,'v');
label(s,'MSP60K: A = 57, D = 768',1254,379,291,28,{size:16,color:muted});
const attrs=block(s,'Attribute names\nAdult · Backpack',55,455,183,69,'t',18);
const text=block(s,'Mamba text\n+ soft prompt',271,455,146,69,'t',18);
const diff=block(s,'Attribute − style\n[B,A,D]',450,455,154,69,'t',18);
const init=block(s,'Query init\nq₀ + text difference',994,455,218,69,'t',18);
arrow(s,attrs,text,'t');arrow(s,text,diff,'t');arrow(s,diff,init,'t');
route(s,diff,mainStack,[[552,427],[552,283]],'t','top','left');
arrow(s,init,dec,'t','top','bottom');
const imageStats=block(s,'Image statistics φ(x)\nfrom preprocessed RGB',55,568,263,60,'g',18);
const gate=block(s,'q₀ and Wφ(x) → s\nlog g = log σ(s) [B,A]',367,568,237,60,'g',18);
arrow(s,imageStats,gate,'g');
const prior=block(s,'Fine-token scores + log g\nthen one joint softmax',655,568,260,60,'g',18);
arrow(s,gate,prior,'g');
route(s,prior,dec,[[947,598],[947,354]],'g','right','left');
label(s,'Per image × attribute',1264,453,277,29,{size:18,bold:true,color:C.g[1]});
label(s,'Shared across heads\nand fine-token positions',1264,490,277,70,{size:18,color:muted});
rule(s,652);
panel(s,'Training only',55,669,300);
const views=block(s,'Reference + down/up views',55,719,334,61,'l',20);
const tied=block(s,'Two forwards · shared weights',440,719,334,61,'l',20);
const losses=block(s,'WBCE + ASL on both views\nKL: reference stop-grad → degraded',825,710,387,79,'l',18);
const objective=block(s,'Mean classification\n+ 0.1 × KL',1264,719,281,61,'l',20);
arrow(s,views,tied,'l','right','left',true);
arrow(s,tied,losses,'l','right','left',true);
arrow(s,losses,objective,'l','right','left',true);
label(s,'Solid: single-image forward   ·   Dashed: training only   ·   P1: pilot configuration',55,806,1490,27,{size:16,color:muted});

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
await (await PresentationFile.exportPptx(p)).save('tmp/cd-par-architecture-v2/draft.pptx');
