import fs from 'node:fs/promises';
import path from 'node:path';
import {Presentation,PresentationFile} from '@oai/artifact-tool';
const root=process.cwd();
const base='experiments/par_publication_report/outputs/v1';
const source='experiments/par_robustness_paper';
const p=Presentation.create({slideSize:{width:1280,height:720}});
const navy='#12293C', ink='#173044', teal='#007F77', muted='#476273', pale='#E8F4F0', white='#FFFFFF';
const none={fill:'none',width:0};
function rect(s,x,y,w,h,fill){return s.shapes.add({geometry:'rect',position:{left:x,top:y,width:w,height:h},fill,line:none});}
function tx(s,t,x,y,w,h,size=25,color=ink,bold=false){
 const z=s.shapes.add({geometry:'textbox',position:{left:x,top:y,width:w,height:h},fill:'none',line:none});
 z.text=t;z.text.style={typeface:'Liberation Sans',fontSize:size,color,bold,insets:{left:0,right:0,top:0,bottom:0}};return z;
}
function page(title,sub,notes){
 const s=p.slides.add();s.background.fill=white;
 rect(s,60,57,42,5,teal);tx(s,title,60,78,1160,61,40,navy,true);
 if(sub)tx(s,sub,62,144,1156,43,21,muted);
 rect(s,60,665,1160,1,'#CFDDD9');tx(s,'CD-PAR  /  Nhận diện thuộc tính người đi bộ',60,676,950,26,15,muted);
 tx(s,String(p.slides.items.length).padStart(2,'0'),1167,676,55,26,15,muted);
 s.speakerNotes.text=notes;return s;
}
async function img(s,f,x,y,w,h,alt){
 const b=await fs.readFile(f);s.images.add({blob:new Uint8Array(b),contentType:'image/png',alt,fit:'contain',position:{left:x,top:y,width:w,height:h}});
}
function rows(s,items,x,y,w,step=91){
 for(const [i,[title,body]] of items.entries()){
  tx(s,title,x,y+i*step,w,33,23,teal,true);
  tx(s,body,x,y+34+i*step,w,step-35,21);
 }
}
const casePath=(n,t)=>`${base}/cases/case_0${n}_resolution__${t}.png`;
let s=p.slides.add();s.background.fill=navy;
rect(s,62,108,58,5,'#4DE1AC');
tx(s,'CD-PAR',60,134,700,46,29,'#4DE1AC',true);
tx(s,'Nhận diện thuộc tính\nngười đi bộ khi ảnh\nsuy giảm chất lượng',58,200,730,260,57,white,true);
tx(s,'MSP60K · PA-100K · PETA',62,500,690,42,25,'#B6D5D7');
await img(s,casePath(1,'clean'),830,98,330,472,'Ảnh MSP60K tham chiếu');
s.speakerNotes.text='Bản trình bày PAR. Ảnh MSP60K từ gallery nội bộ; quyền công bố lại cần xác nhận.';
s=page('Bài toán nhận diện đa nhãn','Một crop người đi bộ có thể mang nhiều thuộc tính cùng lúc.',`${base}/REPORT_USECASES.md; Jin et al., MSP60K (AAAI 2025), https://ojs.aaai.org/index.php/AAAI/article/view/32434`);
await img(s,casePath(1,'clean'),70,195,440,405,'Crop tham chiếu MSP60K');
rows(s,[['Đầu vào','Ảnh RGB của một người, kích thước gốc thay đổi.'],['Đầu ra','Một xác suất cho mỗi thuộc tính. MSP60K có 57 nhãn.'],['Quyết định','Mỗi thuộc tính nhận nhãn dương khi p > 0,5.']],570,215,620,109);
s=page('Mức suy giảm trên cùng một ảnh','MSP60K · giữ nguyên nhãn, ID và kích thước cuối của crop',`${source}/claims_evidence.md; ${base}/protocol.md`);
for(const [i,tag] of ['clean','x2','x4','x8'].entries()){
 const x=64+292*i;await img(s,casePath(1,tag),x,199,270,363,tag);
 tx(s,['Tham chiếu','×2','×4','×8'][i],x+54,581,210,35,23,teal,true);
}
s=page('Kiến trúc C3 và C3_MS','C3_MS bổ sung token chi tiết vào bộ giải mã query thuộc tính.',`${base}/REPORT_ARCHITECTURE.md; eopar/models/backbone.py`);
const steps=[['Crop RGB','VMamba'],['Token thị giác','32 chính + 128 chi tiết'],['Query thuộc tính','Điều kiện hóa bằng Mamba text'],['Logits → sigmoid','Một xác suất mỗi nhãn']];
for(const [i,[a,b]] of steps.entries()){
 const x=62+i*296;rect(s,x,240,265,141,pale);tx(s,a,x+15,264,235,44,22,navy,true);tx(s,b,x+15,315,232,57,18,muted);
 if(i<3)tx(s,'→',x+266,287,29,42,26,teal,true);
}
tx(s,'C3 dùng token chính. C3_MS sử dụng thêm token chi tiết.',62,445,1145,68,27);
s=page('Protocol đánh giá','Cùng preprocessing và cách tính điểm trong mỗi phép so sánh.',`${source}/claims_evidence.md; server_snapshots/par_clean_20261118/results/REPORT_CLEAN_BENCHMARK.md`);
rows(s,[['MSP60K · 23.822 ảnh test','Cùng C3_MS và 30 epoch. So train clean với augmentation độ phân giải, seed 42.'],['PA-100K và PETA · ảnh chuẩn','So C3 với C3_MS qua seed 42, 43 và 44. Mỗi dataset dùng split và tập nhãn riêng.'],['Hai chỉ số chính','mA cân bằng theo lớp dương/âm của từng thuộc tính. Mean-instance F1 tính F1 từng ảnh rồi lấy trung bình.']],62,208,1155,125);
const metrics=JSON.parse(await fs.readFile('tmp/cd-par-build/metrics.json','utf8'));
function comparison(s,tags){
 const x=[70,540,750,979];
 const cols=['Điều kiện','Train clean','Augmentation','Δ mA'];
 rect(s,61,204,1158,55,navy);
 cols.forEach((v,i)=>tx(s,v,x[i],218,i===0?445:213,38,21,white,true));
 tags.forEach(([tag,label],i)=>{
  const y=266+i*75; if(i%2===0)rect(s,61,y-4,1158,58,'#F1F7F5');
  const a=metrics.clean[tag],b=metrics.mixed[tag];
  [label,a.toFixed(2)+'%',b.toFixed(2)+'%',((b-a)>=0?'+':'')+(b-a).toFixed(2)+' đ.'].forEach((v,j)=>tx(s,v,x[j],y+9,j===0?455:203,35,23,j===3?teal:ink,j===3));
 });
}
s=page('Kết quả giảm độ phân giải','MSP60K test · mA (%) · 23.822 ảnh · một seed',`${source}/EVIDENCE.md; evidence/msp60k/tables/summary.csv; evidence/msp60k/tables/bootstrap.json`);
comparison(s,[['clean','Tham chiếu'],['x2','Bicubic ×2'],['x4','Bicubic ×4'],['x8','Bicubic ×8']]);
tx(s,'×8: +14,78 điểm mA · CI 95% theo ảnh: +14,44 đến +15,13',65,587,1140,42,23,teal,true);
s=page('Kết quả Gaussian blur và noise','MSP60K test · mA (%) · một seed',`${source}/evidence/msp60k/tables/summary.csv`);
comparison(s,[['blur_r4','Blur · bán kính 4 px'],['noise_s8','Noise · σ = 8'],['noise_s16','Noise · σ = 16'],['noise_s32','Noise · σ = 32']]);
tx(s,'Gain trên blur lớn hơn noise. Ở σ = 8, mA giảm 0,69 điểm.',65,590,1140,42,23,teal,true);
s=page('Kết quả ảnh chuẩn trên PA-100K và PETA','Mean ± sample std qua ba seed · C3 và C3_MS train 30 epoch','server_snapshots/par_clean_20261118/results/seed_summary.csv');
const clean=JSON.parse(await fs.readFile('tmp/cd-par-build/clean.json','utf8'));
rect(s,61,209,1158,52,navy);
const positions=[73,335,523,852];
['Dataset','Model','mA (%)','Mean-instance F1 (%)'].forEach((v,i)=>tx(s,v,positions[i],221,330,35,21,white,true));
clean.forEach((r,i)=>{
 const y=268+i*69;if(i%2===0)rect(s,61,y-2,1158,60,'#F1F7F5');
 [r.dataset.toUpperCase(),r.model,r.ma,r.f1].forEach((v,j)=>tx(s,v,positions[j],y+10,310,38,23));
});
tx(s,'PA-100K: mA giảm 0,73 điểm. PETA: mean-instance F1 tăng 1,25 điểm.',65,579,1150,46,22,teal,true);
s=page('Ca cải thiện và ca thất bại tại ×8','Hai ảnh validation được chọn theo thay đổi số quyết định đúng.',`${base}/cases/case_index.csv; ${base}/REPORT_USECASES.md. Cases use validation predictions, not the test aggregate.`);
for(const [i,c] of [1,4].entries()){
 const x=61+i*585;
 tx(s,i===0?'Ca cải thiện':'Ca suy giảm',x,193,525,40,25,teal,true);
 for(const [j,tag] of ['clean','x8'].entries()){
  await img(s,casePath(c,tag),x+240*j,245,220,273,tag);
  tx(s,tag==='clean'?'Tham chiếu':'×8',x+60+240*j,525,170,32,19,muted);
 }
 const detail=i===0?'+16 quyết định đúng ở ×8':'−11 quyết định đúng ở ×8';
 tx(s,detail,x,569,525,32,21,ink,true);
}
tx(s,'So augmentation với train clean. GT, xác suất, FP và FN có trong báo cáo use case.',62,620,1150,32,18,muted);
s=page('Pilot điều tiết token chi tiết','Gate theo thuộc tính điều chỉnh attention bằng thống kê từ ảnh hiện tại.',`${source}/claims_evidence.md; ${source}/evidence/pilot/status.json`);
rows(s,[['B1_pair và B2','Cùng cặp ảnh tham chiếu–suy giảm. B2 thêm KL Bernoulli với teacher detach.'],['P0 và P1','Cùng số tham số. P0 nhận vector chất lượng cố định. P1 nhận thống kê ảnh thực tế.'],['Tiến độ','P1 đã qua smoke ở batch 8. Kết quả hiệu quả mô hình chờ pilot 5 epoch.']],62,215,1155,118);
s=page('Các bước xác nhận kết quả','',`${source}/claims_evidence.md`);
rows(s,[['1. Chốt pilot','So P1 với B2, gate tĩnh và P1 tráo thống kê ảnh. Chọn trên validation.'],['2. Chạy ba seed','Dùng checkpoint khóa trước test. Đo AREA→bilinear và motion blur giữ riêng.'],['3. Hoàn thiện báo cáo','Báo mean ± std qua seed, CI theo ảnh, nhóm thuộc tính và các trường hợp thất bại.']],62,193,1155,136);
await (await PresentationFile.exportPptx(p)).save('tmp/cd-par-build/draft.pptx');
