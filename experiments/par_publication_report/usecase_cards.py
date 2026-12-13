"""Render the test1.jpg layout from checksum-verified predictions."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .core import FAMILIES, MODES, atomic_json, load_json, read_prediction, sha

SIZE = (1382, 1033)
NAMES = {'clean': 'C3_MS · Clean training', 'mixed': 'C3_MS · Resolution augmentation'}
SLUGS = {'clean': 'clean_train', 'mixed': 'resolution_aug'}


def percent(p):
    for digits in range(1, 9):
        value = f'{100*float(p):.{digits}f}'
        if float(value) != 50 or p == .5:
            return value + '%'
    return f'{100*float(p):.12g}%'


def box(draw, x, width, entries, color):
    for size in range(24, 9, -1):
        font = ImageFont.truetype('DejaVuSans.ttf', size)
        lines = []
        for entry in entries:
            line = ''
            for word in entry.split():
                trial = f'{line} {word}'.strip()
                if line and draw.textlength(trial,font=font)>width-16:
                    lines.append(line)
                    line = word
                else:
                    line = trial
            lines.append(line)
        step = sum(font.getmetrics())
        height = len(lines)*step+16
        longest = max(draw.textlength(line,font=font) for line in lines)
        if height<=930 and longest<=width-16:
            break
    else:
        raise ValueError('Text cannot fit test1 canvas')
    draw.rounded_rectangle((x,88,x+int(longest)+17,88+height),radius=6,fill=color,outline='#a8b7af',width=2)
    for i,line in enumerate(lines):
        draw.text((x+8,96+step*i),line,font=font,fill='#172125')
    return size


def draw_card(source, path, title, attrs, labels, scores):
    pos, pred = labels==1, scores>.5
    tp,fp,fn = pos&pred,~pos&pred,pos&~pred
    truth = [f'- {a}' for a in attrs[pos]]
    predictions = [f"- {attrs[i]}: {percent(scores[i])} {'✓' if pos[i] else '✗ (FP)'}"
                   for i in np.flatnonzero(pred)]
    missed = [f'- {attrs[i]}: {percent(scores[i])} ✗ (FN)' for i in np.flatnonzero(fn)]
    canvas = Image.new('RGB',SIZE,'white')
    with Image.open(source) as image:
        crop = ImageOps.contain(image.convert('RGB'),(660,972),method=Image.Resampling.LANCZOS)
    canvas.paste(crop,(15+(660-crop.width)//2,46))
    draw = ImageDraw.Draw(canvas)
    draw.text((15,10),title,font=ImageFont.truetype('DejaVuSans.ttf',24),fill='#121212')
    gt = box(draw,700,316,['Ground Truth:']+(truth or ['—']),'#dcf5de')
    ps = box(draw,1030,344,['Prediction (p > 50%):']+(predictions or ['—'])+
             ['', 'Missed:']+(missed or ['—']),'#e3f3f7')
    canvas.save(path,dpi=(300,300))
    with Image.open(path) as image:
        if image.size!=SIZE:
            raise ValueError('Unexpected card size')
        image.verify()
    return dict(tp=attrs[tp].tolist(),fp=attrs[fp].tolist(),fn=attrs[fn].tolist(),
                truth=attrs[pos].tolist(),font_px=[gt,ps])


def csv_rows(path):
    with path.open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def render(output, preview=False, stage='validation'):
    target = output/'test1_cards'
    target.mkdir(exist_ok=True)
    lock = load_json(output/'manifests/checkpoint_manifest.json')
    cases = csv_rows(output/'cases/case_index.csv')
    index = defaultdict(list)
    for row in csv_rows(output/'cases/case_predictions.csv'):
        index[row['case'],row['condition'],row['model']].append(row)
    if preview:
        cases = [c for c in cases if c['condition']=='x8' and c['category'] in ('improvement','regression')]
    cache = {}
    entries = []
    for case in cases:
        source = output/'cases'/case['image_file']
        if sha(source)!=case['image_sha256']:
            raise ValueError('Case PNG hash differs')
        with Image.open(source) as image:
            if image.size!=(int(case['width']),int(case['height'])):
                raise ValueError('Case PNG dimensions differ')
        tag = case['condition']
        for mode in MODES:
            checkpoint = lock['checkpoints'][mode]['sha256']
            rows = index[case['case'],tag,mode]
            path = output/f'predictions/{stage}/{mode}/{tag}.npz'
            if path not in cache:
                cache[path] = read_prediction(path)
            data, meta = cache[path]
            ids = np.flatnonzero(data['names']==case['image_id'])
            if len(ids)!=1 or checkpoint!=case[f'{mode}_checkpoint'] or checkpoint!=meta['evidence']['checkpoint_sha256']:
                raise ValueError('Case checkpoint or ID differs')
            idx = ids[0]
            attrs, labels, scores = data['attributes'],data['labels'][idx],data['clean'][idx]
            if ('image_sha256' in data and data['image_sha256'][idx]!=case['image_sha256']):
                raise ValueError('Case inference image differs')
            if (attrs.tolist()!=lock['attributes'] or attrs.tolist()!=[r['attribute'] for r in rows]
                    or not np.array_equal(labels,[int(r['label']) for r in rows])
                    or not np.array_equal(scores.astype(float),[float(r['probability']) for r in rows])
                    or not np.array_equal(scores>.5,[int(r['decision']) for r in rows])
                    or not np.array_equal((scores>.5)==labels,[r['correct']=='True' for r in rows])
                    or any(r['image_id']!=case['image_id'] for r in rows)):
                raise ValueError('Case CSV differs from source prediction')
            filename = f"{case['case'].rsplit('_',1)[0]}__{tag}__{SLUGS[mode]}.png"
            card = target/filename
            details = draw_card(source,card,f"{NAMES[mode]} | {case['image_id']} | {tag}",attrs,labels,scores)
            entries.append(dict(case,mode=mode,card=filename,card_sha256=sha(card),checkpoint_sha256=checkpoint,
                                prediction=str(path.relative_to(output)),prediction_sha256=meta['predictions_sha256'],**details))
    if not preview:
        if len(entries)!=2*len(cases) or len({e['card'] for e in entries})!=len(entries):
            raise ValueError('Incomplete or duplicate cards')
        atomic_json(target/'evidence.json',entries)
        write_report(output,entries)


def write_report(output, entries):
    cases = defaultdict(list)
    for entry in entries:
        cases[entry['case']].append(entry)
    lines = ['# Use case PAR theo mẫu test1.jpg','',
             f'**{len(cases)} mẫu validation, {len(entries)} ảnh kết quả.** Mỗi ảnh dùng một checkpoint và một điều kiện.',
             'Khung xanh lá liệt kê nhãn dương. Khung xanh lam hiển thị dự đoán dương, xác suất, FP và FN trong mục Missed. Ngưỡng p > 0,5.',
             '', 'Bốn nhóm được chọn theo số quyết định đúng và lỗi phát sinh khi suy giảm. '
             'Các mẫu minh họa gồm cải thiện, ổn định, cùng mắc lỗi và suy giảm.',
             '', '[Báo cáo kiến trúc](REPORT_ARCHITECTURE.md) · [Đủ 57 xác suất](cases/case_predictions.csv) · '
             '[ID và tham số ảnh](cases/case_index.csv) · [Hash và TP/FP/FN từng PNG](test1_cards/evidence.json)']
    names = {'resolution':'Giảm độ phân giải','blur':'Gaussian blur','noise':'Gaussian noise'}
    categories = {'improvement':'Cải thiện','stable':'Ổn định','shared_failure':'Cùng mắc lỗi','regression':'Suy giảm'}
    for family, tags in FAMILIES.items():
        lines += ['',f'## {names[family]}']
        groups = [rows for rows in cases.values() if rows[0]['family']==family]
        if not groups:
            lines += ['',f'Đang chờ prediction GPU. [Xem trước ảnh đầu vào](figures/input_preview_{family}.png)']
        elif len(groups)<4:
            lines += ['',f'{len(groups)}/4 nhóm có mẫu đạt tiêu chí.']
        for rows in groups:
            first = rows[0]
            lines += ['',f"### {first['case']} · {categories[first['category']]}",'',
                      f"ID **{first['image_id']}**, kích thước {first['width']} × {first['height']} px. "
                      f"Chênh lệch số quyết định đúng ở mức nặng nhất là {int(first['delta_correct_at_heaviest']):+d}/57 (augmentation trừ clean)."]
            for tag in tags:
                lines += ['',f'#### {tag}']
                for entry in (r for r in rows if r['condition']==tag):
                    lines += ['',f"**{NAMES[entry['mode']]}**",'',
                              f"![{entry['case']} {tag} {entry['mode']}](test1_cards/{entry['card']})"]
            lines += ['', 'Ở mức nặng nhất:']
            for mode in MODES:
                start = next(r for r in rows if r['mode']==mode and r['condition']=='clean')
                end = next(r for r in rows if r['mode']==mode and r['condition']==tags[-1])
                changed = set(start['tp']+start['fp']) ^ set(end['tp']+end['fp'])
                lines += [f"- **{NAMES[mode]}** có {len(end['tp'])} TP, {len(end['fp'])} FP, {len(end['fn'])} FN. "
                          f"FP gồm {', '.join(end['fp'][:4]) or '∅'}. FN gồm {', '.join(end['fn'][:4]) or '∅'}. "
                          f"Đổi quyết định so với clean gồm {', '.join(sorted(changed)) or '∅'}."]
    lines += ['', 'Các crop dùng trong bản nội bộ. Quyền công bố lại ảnh cần xác nhận theo điều khoản dataset. '
              '[Nguồn OpenPAR](https://github.com/Event-AHU/OpenPAR)']
    (output/'REPORT_USECASES.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--preview',action='store_true')
    parser.add_argument('--stage',choices=('validation','smoke'),default='validation')
    args = parser.parse_args()
    render(args.output,args.preview,args.stage)
