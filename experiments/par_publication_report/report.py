import argparse
import csv
import io
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from eopar.eval.metrics import par_metrics, risk_coverage

from .core import (CONDITIONS, FAMILIES, MODES, atomic_json, digest_bytes, image_bytes,
                   load_json, paired, read_prediction, records, sha)

DISPLAY = {'clean': 'Clean training', 'mixed': 'Resolution augmentation'}
LABEL = dict(zip(CONDITIONS, ('Clean', '×2', '×4', '×8', 'r=1 px', 'r=2 px', 'r=4 px',
                              'σ=8', 'σ=16', 'σ=32')))
COLORS = {'clean': '#345995', 'mixed': '#a84020'}


def csv_table(path, rows):
    if not rows:
        return
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(fig, path, formats=('png', 'pdf', 'svg')):
    for ext in formats:
        fig.savefig(path.with_suffix('.'+ext), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def verified(output, stage):
    data, metadata = {}, {}
    reference = None
    lock = output/'manifests/checkpoint_manifest.json'
    for mode in MODES:
        tags = CONDITIONS if stage != 'validation' else FAMILIES['resolution']
        if stage != 'validation':
            marker = load_json(output/f'metrics/{stage}/{mode}/complete.json')
            if (marker['state'] != 'COMPLETE' or marker['lock_sha256'] != sha(lock)
                    or set(marker['metrics']) != set(tags)):
                raise ValueError('Missing or stale evaluation marker')
        for tag in tags:
            path = output/f'predictions/{stage}/{mode}/{tag}.npz'
            if stage != 'validation' and sha(path.with_suffix('.json')) != marker['metrics'][tag]:
                raise ValueError('Result digest differs')
            arrays, result = read_prediction(path)
            if reference is None:
                reference = arrays
            paired(reference, arrays)
            if stage != 'validation':
                expected = load_json(lock)['checkpoints'][mode]
                e = result['evidence']
                if e['checkpoint_sha256'] != expected['sha256'] or e['epoch'] != expected['epoch']:
                    raise ValueError('Unexpected checkpoint')
                other = data.get(('clean', tag))
                if other is not None and not np.array_equal(other['image_sha256'], arrays['image_sha256']):
                    raise ValueError('Models saw different image bytes')
            data[mode, tag] = arrays
            metadata[mode, tag] = result
    return data, metadata


def group(name):
    n = name.lower()
    if any(key in n for key in ('glass', 'spectacle')):
        return 'eyewear'
    if any(key in n for key in ('shoe', 'boot', 'sandal', 'footwear')):
        return 'footwear'
    if any(key in n for key in ('bag', 'hat', 'cap', 'umbrella', 'mask', 'scarf', 'glove', 'accessor')):
        return 'accessories'
    return 'other'


def bootstrap(data, tags):
    labels = data['clean', tags[0]]['labels'] == 1
    n = len(labels)
    blocks = []
    for tag in tags:
        a = data['clean', tag]['clean'] > .5
        b = data['mixed', tag]['clean'] > .5
        diff = b.astype(np.int8)-a
        blocks += [diff*labels, -diff*~labels]
    blocks += [labels, ~labels]
    counts = np.concatenate(blocks, axis=1).astype(np.float64)
    rng = np.random.default_rng(42)
    values = []
    for start in range(0, 2000, 64):
        weights = np.stack([np.bincount(rng.integers(0, n, n), minlength=n)
                            for _ in range(min(64, 2000-start))])
        totals = np.split(weights @ counts, len(blocks), axis=1)
        values.extend(np.mean([50*np.mean(totals[2*i]/np.maximum(totals[-2], 1)
                                          +totals[2*i+1]/np.maximum(totals[-1], 1), axis=1)
                               for i in range(len(tags))], axis=0))
    delta = np.mean([100*(par_metrics(data['mixed', t]['clean'], labels)['mA']-
                          par_metrics(data['clean', t]['clean'], labels)['mA']) for t in tags])
    return dict(delta_mA_pp=float(delta), ci95_pp=np.quantile(values,[.025,.975]).tolist(),
                tags=tags, draws=2000, seed=42, unit='image')


def tables(output, data, metadata, rows, dedup):
    all_rows, attrs, strata, groups, coverage, performance = [], [], [], [], [], []
    size = np.array([min(rows[k]['width'],rows[k]['height']) for k in next(iter(data.values()))['names']])
    for (mode, tag), arrays in data.items():
        info = metadata[mode, tag]
        p, y = arrays['clean'], arrays['labels']
        subsets = {'official': np.ones(len(p),bool)}
        if dedup is not None:
            subsets['dedup'] = np.isin(arrays['names'], list(dedup))
            if int(subsets['dedup'].sum()) != len(dedup):
                raise ValueError('Dedup IDs differ from prediction IDs')
        for subset, mask in subsets.items():
            m = par_metrics(p[mask],y[mask])
            baseline = par_metrics(data[mode,'clean']['clean'][mask],y[mask])
            rc = risk_coverage(p[mask],y[mask],np.maximum(p[mask],1-p[mask]))
            row = dict(mode=mode, condition=tag, subset=subset, samples=int(mask.sum()),
                       epoch=info['evidence'].get('epoch', info['evidence'].get('selected_epoch')),
                       seed=42, checkpoint_sha256=info['evidence']['checkpoint_sha256'],
                       mA_pct=100*m['mA'], mean_instance_F1_pct=100*m['instance_f1_mean'],
                       accuracy_pct=100*m['instance_accuracy'], precision_pct=100*m['instance_precision'],
                       recall_pct=100*m['instance_recall'], drop_mA_pp=100*(baseline['mA']-m['mA']),
                       brier=float(np.mean((p[mask]-y[mask])**2)), aurc=rc['aurc'])
            all_rows.append(row)
            for target, point in rc['at_coverage'].items():
                coverage.append(dict(mode=mode, condition=tag, subset=subset, target=target, **point))
            if subset != 'official':
                continue
            for i, name in enumerate(arrays['attributes']):
                pos, neg = m['positive_support'][i], m['negative_support'][i]
                attrs.append(dict(mode=mode, condition=tag, attribute=name, group=group(name),
                                  mA_pct=100*m['per_attribute_mA'][i], positives=pos, negatives=neg,
                                  low_support=min(pos,neg)<25))
            for lower, upper in ((1,16),(16,32),(32,64),(64,128),(128,1000000)):
                mask = (size>=lower)&(size<upper)
                if mask.any():
                    score = par_metrics(p[mask],y[mask])
                    strata.append(dict(mode=mode, condition=tag, min_px=lower, max_px_exclusive=upper,
                                       samples=int(mask.sum()), mA_pct=100*score['mA'],
                                       attributes_low_support=int((np.minimum(score['positive_support'],score['negative_support'])<25).sum())))
        if 'performance' in info:
            e = info['evidence']
            performance.append(dict(mode=mode, condition=tag, **{k:e[k] for k in
                ('gpu','batch','precision','params_total','params_trainable')}, **info['performance']))
    for mode, tag in data:
        for family in ('eyewear','footwear','accessories','other'):
            items = [a for a in attrs if a['mode']==mode and a['condition']==tag and a['group']==family]
            if items:
                groups.append(dict(mode=mode, condition=tag, group=family, attributes=len(items),
                                   mA_pct=float(np.mean([a['mA_pct'] for a in items])),
                                   low_support_attributes=sum(a['low_support'] for a in items)))
    for name, content in [('summary',all_rows),('per_attribute',attrs),('resolution_strata',strata),
                          ('attribute_groups',groups),('risk_coverage',coverage),('performance',performance)]:
        csv_table(output/'tables'/f'{name}.csv',content)
    return all_rows, attrs


def plots(output, data, summary, attrs, ci, split):
    figures = output/'figures'
    values = {(r['mode'],r['condition']):r for r in summary if r['subset']=='official'}
    for family, tags in FAMILIES.items():
        if ('clean', tags[-1]) not in data:
            continue
        fig, axes = plt.subplots(1,2,figsize=(8.2,3.3),layout='constrained')
        for ax, key, title in zip(axes, ('mA_pct','mean_instance_F1_pct'), ('mA (%)','Mean-instance F1 (%)')):
            for mode in MODES:
                ax.plot(range(4),[values[mode,t][key] for t in tags],marker='o',label=DISPLAY[mode],color=COLORS[mode])
            ax.set(ylabel=title,xticks=range(4),xticklabels=[LABEL[t] for t in tags])
            ax.grid(axis='y',alpha=.25)
        axes[0].legend(fontsize=8)
        fig.suptitle(f'{family.capitalize()} robustness · MSP60K {split} · seed 42')
        save_figure(fig,figures/f'{family}_curve')
    fig, ax = plt.subplots(figsize=(6,2.5),layout='constrained')
    for i,(name,item) in enumerate(ci.items()):
        mean = item['delta_mA_pp']
        lo,hi = item['ci95_pp']
        ax.hlines(i,lo,hi,color=COLORS['mixed'],linewidth=2)
        ax.scatter(mean,i,color=COLORS['mixed'],zorder=3)
    ax.axvline(0,color='.45',ls='--')
    ax.set(yticks=range(len(ci)),yticklabels=list(ci),xlabel='Δ mA (percentage points), 95% image bootstrap CI')
    save_figure(fig,figures/'paired_delta')
    worst = [tags[-1] for tags in FAMILIES.values() if ('clean',tags[-1]) in data]
    chosen = [r['attribute'] for r in attrs if r['mode']=='clean' and r['condition']=='clean'
              and r['group']!='other']
    if chosen:
        lookup = {(r['mode'],r['condition'],r['attribute']):r for r in attrs}
        matrix = [[lookup['mixed',t,a]['mA_pct']-lookup['clean',t,a]['mA_pct'] for t in worst] for a in chosen]
        fig, ax = plt.subplots(figsize=(5,max(3,.34*len(chosen))),layout='constrained')
        limit = max(1,np.abs(matrix).max())
        heat = ax.imshow(matrix,aspect='auto',cmap='RdBu',vmin=-limit,vmax=limit)
        ax.set(yticks=range(len(chosen)),yticklabels=[a+(' *' if lookup['clean','clean',a]['low_support'] else '') for a in chosen],
               xticks=range(len(worst)),xticklabels=[LABEL[t] for t in worst],title='Attribute Δ mA (* low support)')
        fig.colorbar(heat,ax=ax,label='Mixed − clean (pp)')
        save_figure(fig,figures/'attribute_heatmap')
    fig, axs = plt.subplots(1,len(worst),figsize=(4.2*len(worst),3.3),squeeze=False,layout='constrained')
    for ax, tag in zip(axs[0],worst):
        for mode in MODES:
            item = data[mode,tag]
            p,y = item['clean'].ravel(),item['labels'].ravel()
            score = np.maximum(p,1-p)
            order = np.argsort(-score,kind='stable')
            ends = np.r_[np.flatnonzero(np.diff(score[order])!=0),len(order)-1]
            risk = np.cumsum((p[order]>.5)!=y[order])[ends]/(ends+1)
            ax.step((ends+1)/len(p),risk,where='pre',label=DISPLAY[mode],color=COLORS[mode])
        ax.set(xlabel='Coverage',ylabel='Attribute decision error',title=LABEL[tag])
        ax.legend(fontsize=8)
    save_figure(fig,figures/'risk_coverage')


def case_panels(output, root, rows, predictions):
    target = output/'cases'
    reference = predictions['clean','clean']
    names, attributes, labels = (reference[k] for k in ('names','attributes','labels'))
    fine = np.array([group(a)!='other' for a in attributes])
    used, manifest, predictions_csv, overview = set(), [], [], []
    for family_number,(family,tags) in enumerate(FAMILIES.items()):
        if ('clean',tags[-1]) not in predictions:
            continue
        raw = np.stack([[predictions[m,t]['clean'] for t in tags] for m in MODES])
        decisions = raw > .5
        correct = decisions == labels[None,None]
        delta = correct[1,-1].sum(1)-correct[0,-1].sum(1)
        new_shared_error = (correct[:,0].all(0)&~correct[:,-1].any(0)).sum(1)
        stable = (decisions==decisions[:,:1]).all(axis=(0,1,3))
        fine_relevant = ((decisions[:,0]!=decisions[:,-1]).any(0)&fine | ((labels==1)&fine)).sum(1)
        categories = [('improvement',delta>0,-delta),('stable',stable,-correct[:,-1].sum(axis=(0,2))),
                      ('shared_failure',new_shared_error>0,-new_shared_error),('regression',delta<0,delta)]
        for category_number,(category,eligible,priority) in enumerate(categories):
            candidates = [i for i in np.flatnonzero(eligible) if names[i] not in used]
            if not candidates:
                continue
            idx = min(candidates,key=lambda i:(priority[i],-fine_relevant[i],names[i]))
            name = str(names[idx])
            used.add(name)
            stem = f'case_{family_number*4+category_number+1:02d}_{family}'
            changed = (decisions[:,:,idx]!=decisions[:,:1,idx]).any(axis=(0,1))
            changed |= (decisions[0,:,idx]!=decisions[1,:,idx]).any(axis=0)
            attrs = sorted(range(len(attributes)),key=lambda i:(not changed[i],not labels[idx,i],attributes[i]))[:6]
            row = rows[name]
            fig = plt.figure(figsize=(12,6),layout='constrained')
            gs = fig.add_gridspec(2,4,height_ratios=[2.6,2])
            images = []
            for i,tag in enumerate(tags):
                raw_image = image_bytes(root,row,tag)
                path = target/f'{stem}__{tag}.png'
                path.write_bytes(raw_image)
                checksum = digest_bytes(raw_image)
                for mode in MODES:
                    source = predictions[mode,tag]
                    if 'image_sha256' in source and source['image_sha256'][idx]!=checksum:
                        raise ValueError('Case does not match inference bytes')
                with Image.open(io.BytesIO(raw_image)) as im:
                    images.append(np.asarray(im.convert('RGB')))
                ax = fig.add_subplot(gs[0,i])
                ax.imshow(images[-1])
                ax.set_title(LABEL[tag])
                ax.axis('off')
                for j,mode in enumerate(MODES):
                    for k,attr in enumerate(attributes):
                        predictions_csv.append(dict(case=stem, image_id=name, condition=tag, model=mode,
                            attribute=attr, label=int(labels[idx,k]), probability=float(raw[j,i,idx,k]),
                            decision=int(decisions[j,i,idx,k]), correct=bool(correct[j,i,idx,k])))
                manifest.append(dict(case=stem,image_id=name,family=family,category=category,condition=tag,
                    width=row['width'],height=row['height'],image_file=path.name,image_sha256=checksum,
                    panel=stem+'.png',delta_correct_at_heaviest=int(delta[idx]),
                    clean_checkpoint=load_json(output/'manifests/checkpoint_manifest.json')['checkpoints']['clean']['sha256'],
                    mixed_checkpoint=load_json(output/'manifests/checkpoint_manifest.json')['checkpoints']['mixed']['sha256'],
                    publication_status='Internal draft; dataset image publication permission unverified'))
            ax = fig.add_subplot(gs[1,:])
            ax.axis('off')
            cells = []
            for k in attrs:
                line = [attributes[k],str(labels[idx,k])]
                for i in range(4):
                    line.append(' / '.join(f"{raw[j,i,idx,k]:.3f} {'✓' if correct[j,i,idx,k] else '✗'}" for j in range(2)))
                cells.append(line)
            table = ax.table(cellText=cells,colLabels=['Attribute','GT',*[LABEL[t] for t in tags]],
                             colWidths=[.23,.05,.18,.18,.18,.18],cellLoc='center',bbox=[0,0,1,.93])
            table.auto_set_font_size(False)
            table.set_fontsize(9)
            ax.set_title('Probability and correctness: clean training / resolution augmentation',fontsize=10)
            fig.suptitle(f'{stem} · {category.replace("_"," ")} · Δ correct at highest severity: {delta[idx]:+d}')
            save_figure(fig,target/stem,('png','pdf'))
            if category in ('improvement','regression'):
                overview.append((family,category,images[0],images[-1],LABEL[tags[-1]],int(delta[idx]),stem))
    csv_table(target/'case_index.csv',manifest)
    csv_table(target/'case_predictions.csv',predictions_csv)
    if overview:
        fig, axes = plt.subplots(len(overview),2,figsize=(6,len(overview)*2.3),squeeze=False,layout='constrained')
        for axes_row,(family,category,clean,altered,label,delta,stem) in zip(axes,overview):
            for ax,img,title in zip(axes_row,(clean,altered),
                                    (f'{stem} · clean',f'{label} · {category} ({delta:+d} correct)')):
                ax.imshow(img)
                ax.set_title(title,fontsize=9)
                ax.axis('off')
        save_figure(fig,output/'figures/usecases',('png','pdf'))
    return [(r['case'],r['category'],r['panel']) for r in manifest if r['condition']=='clean']


def build(output, index, final):
    stage = 'test' if final else 'validation'
    split = 'test' if final else 'val'
    lock = load_json(output/'manifests/checkpoint_manifest.json')
    if sha(index)!=lock['benchmark_index_sha256']:
        raise ValueError('Changed index')
    root, _, rows = records(index,split)
    data, metadata = verified(output,stage)
    for directory in ('tables','figures','cases'):
        (output/directory).mkdir(exist_ok=True)
    dedup = None
    if final:
        path = root/'manifests/test_dedup_ids.json'
        if sha(path)!=lock['dedup_sha256']:
            raise ValueError('Changed dedup IDs')
        dedup = set(load_json(path))
    summary, attrs = tables(output,data,metadata,{r['image_id']:r for r in rows},dedup)
    ci = {'×8':bootstrap(data,('x8',)), 'Mean ×2/×4/×8':bootstrap(data,('x2','x4','x8'))}
    atomic_json(output/'tables/bootstrap.json',ci)
    plots(output,data,summary,attrs,ci,split)
    if final:
        root, _, rows = records(index,'val')
        examples, _ = verified(output,'smoke')
    else:
        examples = data
    panels = case_panels(output,root,{r['image_id']:r for r in rows},examples)
    appendix = output/'tables/historical_test.csv'
    lines = ['# PAR dưới suy giảm chất lượng ảnh','',
             f'**MSP60K {split} · {len(next(iter(data.values()))["names"]):,} ảnh · 57 thuộc tính · seed 42.**','']
    if not final:
        lines += ['Bản validation đã kiểm chứng. Benchmark test, blur và noise đang chờ GPU.','']
    lines += ['| Model | Epoch | Điều kiện | mA (%) | F1 theo ảnh (%) | Δ giảm mA (điểm %) |',
              '|---|---:|---|---:|---:|---:|']
    for r in summary:
        if r['subset']=='official':
            lines.append(f"| {DISPLAY[r['mode']]} | {r['epoch']} | {r['condition']} | {r['mA_pct']:.3f} | "
                         f"{r['mean_instance_F1_pct']:.3f} | {r['drop_mA_pp']:.3f} |")
    lines += ['','Hai mô hình dùng AQ/VMamba C3_MS, train 30 epoch, đầu vào 448. Checkpoint chọn theo mA clean validation.',
              '',f"Chênh lệch mA ở ×8 là **{ci['×8']['delta_mA_pp']:+.2f} điểm phần trăm** "
              f"(CI 95% {ci['×8']['ci95_pp'][0]:+.2f} đến {ci['×8']['ci95_pp'][1]:+.2f}). "
              'Bootstrap ghép cặp theo ảnh, 2.000 lần. Khoảng tin cậy phản ánh biến thiên mẫu ảnh của một seed.',
              '',f"Chênh lệch mA trung bình ×2/×4/×8 là **{ci['Mean ×2/×4/×8']['delta_mA_pp']:+.2f} điểm phần trăm**.",
              '', '![Đường độ phân giải](figures/resolution_curve.png)',
              '', '*Resolution robustness for two AQ/VMamba models trained for 30 epochs under different input augmentation policies.*',
              '', '## Phân tích bổ sung','',
              '- [Bảng metric](tables/summary.csv) gồm instance accuracy, precision, recall, Brier và AURC.',
              '- [Theo thuộc tính](tables/per_attribute.csv) và [theo nhóm](tables/attribute_groups.csv). Dấu * trên hình biểu thị support dương hoặc âm dưới 25.',
              '- [Phân tầng theo cạnh ngắn](tables/resolution_strata.csv) dùng kích thước ảnh trước suy giảm.',
              '- [Risk tại coverage 80/90/95%](tables/risk_coverage.csv) dùng confidence nhị phân và giữ cả nhóm điểm bằng nhau.',
              '- [Khoảng tin cậy ghép cặp](tables/bootstrap.json).',
              '', '![Chênh lệch mA](figures/paired_delta.png)',
              '', '*Paired mean-accuracy difference with pointwise 95% image bootstrap intervals.*',
              '', '![Risk–coverage](figures/risk_coverage.png)',
              '', '*Attribute decision risk as the accepted fraction of predictions increases.*']
    if (output/'figures/attribute_heatmap.png').exists():
        lines += ['', '![Thuộc tính](figures/attribute_heatmap.png)',
                  '', '*Difference in mean accuracy for fine-detail attributes at the highest severity.*']
    if final:
        for family in ('blur','noise'):
            lines += ['',f'![{family}](figures/{family}_curve.png)',
                      '',f'*Performance under increasing synthetic Gaussian {family} on the same MSP60K test images.*']
        lines += ['','[Hiệu năng suy luận](tables/performance.csv) ghi CUDA forward batch latency sau warm-up, throughput gồm I/O và VRAM đỉnh.',
                  'Đọc tốc độ theo từng lượt vì tải ngoài có thể thay đổi. Bảng metric gồm tập test chính thức và tập độ nhạy loại trùng.']
    if appendix.exists():
        lines += ['','[Phụ lục test của chín checkpoint lịch sử](tables/historical_test.csv). Các lượt lịch sử dùng seed và checkpoint riêng.']
    lines += ['','## Ví dụ định tính','',
              'Các ảnh dưới đây được chọn theo tiêu chí cố định trong validation. Mỗi panel hiển thị tối đa sáu thuộc tính và bảng đi kèm chứa đủ 57 thuộc tính.',
              '', '*Matched pedestrian crops at increasing corruption severity with ground truth and predictions from both models.*']
    for stem,category,panel in panels:
        lines.append(f'- [{stem} · {category}](cases/{panel})')
    if panels:
        lines += ['','[Hình tổng hợp](figures/usecases.pdf) · [Danh sách case](cases/case_index.csv) · [Xác suất đầy đủ](cases/case_predictions.csv)']
    lines += ['','Ảnh minh họa dùng trong bản nội bộ. Đã kiểm tra nguồn phát hành, quyền công bố lại crop cần được xác nhận theo điều khoản dataset. [OpenPAR](https://github.com/Event-AHU/OpenPAR) · [MSP60K, AAAI 2025](https://ojs.aaai.org/index.php/AAAI/article/view/32434)',
              '', '## Phạm vi kết luận','',
              'Kết quả áp dụng cho hai baseline và các phép suy giảm đã đo trên MSP60K. Mỗi model có một seed. Kết quả theo mẫu minh họa mang tính định tính.',
              '', '[Giao thức](protocol.md) · [Checkpoint và hash](manifests/checkpoint_manifest.json)']
    tmp = output/'REPORT.md.tmp'
    tmp.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tmp.replace(output/'REPORT.md')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--index',type=Path,required=True)
    parser.add_argument('--final',action='store_true')
    args = parser.parse_args()
    build(args.output,args.index,args.final)
