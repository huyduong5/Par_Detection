"""Natural-label validation, seed summaries, run audits, and validation-only MS decisions."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from aq_visibility.workflow.protocol import dump, sha
from aq_visibility.metrics.metrics_aq import visibility_metrics, compute_metrics


def aggregate(paths):
    groups={}
    for path in paths:
        report=json.loads(Path(path).read_text())
        manifest=json.loads((Path(path).parent/'manifest.json').read_text())
        cfg=manifest['config']; key=cfg['variant_id']+('_BG' if cfg['use_background'] else '')
        if manifest.get('diagnostic_smoke'): raise ValueError('Cannot aggregate diagnostic smoke as scientific results')
        matched={k:v for k,v in cfg.items() if k not in ('seed','output_dir','num_workers')}
        group=groups.setdefault(key,dict(seeds=[],rows=[],protocol=dict(split=manifest['split_sha256'],
            pairs=manifest['pairs'],batch=cfg['batch_size'],accumulation=cfg['grad_accum_steps'],
            threshold=report['threshold'],split_name=report['split'],config=matched)))
        identity=dict(split=manifest['split_sha256'],pairs=manifest['pairs'],batch=cfg['batch_size'],
            accumulation=cfg['grad_accum_steps'],threshold=report['threshold'],split_name=report['split'],config=matched)
        if identity!=group['protocol'] or cfg['seed'] in group['seeds']:
            raise ValueError('Mismatched protocols or duplicate seed')
        group['seeds'].append(cfg['seed']);group['rows'].append(report)
    result={}
    for name,g in groups.items():
        summary={}
        for section in ('clean','occluded'):
            summary[section]={}
            for metric in ('mA','accuracy','precision','recall','f1'):
                values=[r.get(section,{}).get(metric) for r in g['rows']]
                values=[v for v in values if v is not None]
                summary[section][metric]=dict(mean=float(np.mean(values)) if values else None,
                    std=float(np.std(values,ddof=1)) if len(values)>1 else None,n=len(values))
        result[name]=dict(seeds=g['seeds'],complete=set(g['seeds'])=={42,43,44},summary=summary,protocol=g['protocol'])
    return result


def natural(predictions, labels_csv, split):
    data=np.load(predictions,allow_pickle=False)
    if 'clean_visibility' not in data: raise ValueError('Natural evaluation needs single-image visibility predictions')
    names={n:i for i,n in enumerate(data['names'].tolist())}; attrs={a:i for i,a in enumerate(data['attributes'].tolist())}
    seen=set(); values=[]; targets=[]; states=[]; regions=[]; images=set()
    for row in csv.DictReader(open(labels_csv)):
        if row['partition']!=split: raise ValueError('Annotation contains another partition; use split-specific adjudicated sheet')
        if not row.get('reviewer') or row.get('natural_occlusion_confirmed','').lower() not in ('yes','true','1'):
            raise ValueError('Natural labels require adjudication and natural-occlusion confirmation')
        key=(row['source_id'],row['attribute'])
        if key in seen: raise ValueError('Duplicate annotation')
        seen.add(key)
        state=row['visibility']
        if state not in ('visible','partial','occluded','uncertain'): raise ValueError('Incomplete visibility label')
        if key[0] not in names or key[1] not in attrs: raise ValueError('Annotation absent from saved predictions')
        images.add(key[0]);states.append(state);regions.append(row['target_region'])
        values.append(float(data['clean_visibility'][names[key[0]],attrs[key[1]]]))
        targets.append(1. if state=='visible' else 0. if state=='occluded' else
                       float(row['visible_fraction']) if state=='partial' and row.get('visible_fraction') else np.nan)
    v,t=np.asarray(values),np.asarray(targets)
    if np.any(np.isfinite(t)&((t<0)|(t>1))): raise ValueError('Visibility fraction outside [0,1]')
    valid=np.isfinite(t)&(np.array(states)!='uncertain')
    # Partial labels remain out of binary metrics even when a supplied fraction is 0/1.
    m=visibility_metrics(v,t,valid)
    binary=np.isin(states,('visible','occluded'))
    bm=visibility_metrics(v,t,binary)
    m.update({k:bm[k] for k in ('vis_acc','vis_auc','vis_binary_support')})
    def region_metrics(region):
        rv=valid&(np.array(regions)==region)
        rm=visibility_metrics(v,t,rv)
        rb=visibility_metrics(v,t,binary&(np.array(regions)==region))
        rm.update({k:rb[k] for k in ('vis_acc','vis_auc','vis_binary_support')})
        return rm
    indices=[names[name] for name in sorted(images)]
    return dict(classification=compute_metrics(data['probabilities'][indices],data['labels'][indices]),kind='natural_human_adjudicated',split=split,images=len(images),metrics=m,
        labels_sha256=sha(labels_csv),predictions_sha256=sha(predictions),
        state_counts={s:states.count(s) for s in ('visible','partial','occluded','uncertain')},
        regions={r:region_metrics(r) for r in set(regions)},
        pilot_complete=len(images)>=100)


def annotation_audit(first, second, adjudicated, split):
    def read(path):
        result={}
        for row in csv.DictReader(open(path)):
            key=(row['source_id'],row['attribute'])
            if row['partition']!=split or key in result:
                raise ValueError('Annotation duplicate or wrong partition')
            if row['visibility'] not in ('visible','partial','occluded','uncertain') or not row['reviewer']:
                raise ValueError('Annotation incomplete')
            if row.get('natural_occlusion_confirmed','').lower() not in ('yes','true','1'):
                raise ValueError('Candidate is not confirmed natural occlusion')
            result[key]=row
        return result
    a,b,c=read(first),read(second),read(adjudicated)
    if set(a)!=set(b) or set(a)!=set(c): raise ValueError('Annotators must label the same image/attribute decisions')
    if any(a[k]['reviewer']==b[k]['reviewer'] for k in a): raise ValueError('Two independent annotator identifiers required')
    disagreements=[list(k) for k in a if a[k]['visibility']!=b[k]['visibility']]
    images={};severity={}
    for k,row in c.items():
        images.setdefault(row['target_region'],set()).add(k[0])
        if row.get('severity') not in ('light','medium','heavy'): raise ValueError('Record light/medium/heavy natural severity')
        severity.setdefault(row['severity'],set()).add(k[0])
    all_images=set().union(*images.values()) if images else set()
    counts={r:len(images.get(r,set())) for r in ('head','upper','lower','shoes')}
    return dict(split=split,images=len(all_images),region_images=counts,
        severity_images={s:len(v) for s,v in severity.items()},decisions=len(a),
        agreement=float(1-len(disagreements)/len(a)) if a else None,disagreements=disagreements,
        pilot_complete=len(all_images)>=100 and all(n>=25 for n in counts.values()),
        label_files={str(p):sha(p) for p in (first,second,adjudicated)})


def small_gate(path, reviewed, ms_paths=None):
    report=json.loads(Path(path).read_text())
    if report.get('split')!='val': raise ValueError('Gate must use validation, never test')
    small=('Glasses','Mask','Leather shoes','Casual shoes','Boots','Sandals','Other shoes')
    overall=report['clean']['mA']
    weak={a:report['per_attr_mA'][a] for a in small if report['per_attr_mA'].get(a) is not None
          and overall is not None and report['per_attr_mA'][a]<overall-.05}
    return dict(kind='multiscale_eligibility',split='val',approved=bool(weak) and reviewed,weak=weak,visual_error_review=reviewed,
                report_path=str(Path(path).resolve()),report_sha256=sha(path),note='Eligibility to test C3_MS, not proof of spatial-detail loss')


def multiscale_comparison(base_paths, ms_paths):
    def read(paths, expected):
        rows={}
        for path in paths:
            r=json.loads(Path(path).read_text())
            manifest=json.loads((Path(path).parent/'manifest.json').read_text())
            cfg=manifest['config']
            if r.get('split')!='val' or cfg['variant_id']!=expected or manifest.get('diagnostic_smoke'):
                raise ValueError('Need scientific validation reports from C3 and C3_MS')
            if cfg['seed'] in rows: raise ValueError('Duplicate seed')
            rows[cfg['seed']]=(r,manifest)
        if set(rows)!={42,43,44}: raise ValueError('Need seeds 42,43,44 for both models')
        return rows
    base,ms=read(base_paths,'C3'),read(ms_paths,'C3_MS')
    small=('Glasses','Mask','Leather shoes','Casual shoes','Boots','Sandals','Other shoes')
    small_delta=[];overall_delta=[]
    for seed in (42,43,44):
        a,am=base[seed];b,bm=ms[seed]
        ignore={'variant_id','use_multiscale','output_dir','num_workers'}
        if ({k:v for k,v in am['config'].items() if k not in ignore}!=
            {k:v for k,v in bm['config'].items() if k not in ignore} or
            am['split_sha256']!=bm['split_sha256'] or am['pairs']!=bm['pairs']):
            raise ValueError('Multiscale comparison changed another factor')
        if any(a['per_attr_mA'].get(x) is None or b['per_attr_mA'].get(x) is None for x in small):
            raise ValueError('Small-attribute support incomplete')
        small_delta.append(np.mean([b['per_attr_mA'][x]-a['per_attr_mA'][x] for x in small]))
        overall_delta.append(b['clean']['mA']-a['clean']['mA'])
    sd,od=float(np.mean(small_delta)),float(np.mean(overall_delta))
    hashes={str(path):sha(path) for path in [*base_paths,*ms_paths]}
    return dict(kind='multiscale_extension',split='val',approved=sd>0 and od>=-.005,
        small_attribute_mA_delta=sd,overall_mA_delta=od,report_sha256=sha(base_paths[0]),reports=hashes)


def audit_runs(root):
    rows=[]
    for path in Path(root).rglob('manifest.json'):
        try: doc=json.loads(path.read_text())
        except (ValueError,OSError): continue
        cfg=doc.get('config',doc.get('resolved_config',{}))
        if not cfg: continue
        v=cfg.get('lambda_v'); c=cfg.get('lambda_c')
        rows.append(dict(path=str(path),name=cfg.get('variant_id',cfg.get('variant')),
            use_attr_queries=cfg.get('use_attr_queries'),use_multiscale=cfg.get('use_multiscale'),
            lambda_v=v,lambda_c=c,classification_only=(v==0 and c==0) if v is not None and c is not None else None,
            note='unknown flags require runner review; name alone does not establish objective'))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='action',required=True)
    h=sub.add_parser('annotation-audit');h.add_argument('--first',required=True);h.add_argument('--second',required=True);h.add_argument('--adjudicated',required=True);h.add_argument('--split',choices=('val','test'),required=True)
    n=sub.add_parser('natural');n.add_argument('--predictions',required=True);n.add_argument('--labels',required=True);n.add_argument('--split',choices=('val','test'),required=True)
    g=sub.add_parser('small-gate');g.add_argument('--report',required=True);g.add_argument('--visual-review-complete',action='store_true')
    s=sub.add_parser('aggregate');s.add_argument('reports',nargs='+')
    m=sub.add_parser('compare-ms');m.add_argument('--base',nargs=3,required=True);m.add_argument('--multiscale',nargs=3,required=True)
    r=sub.add_parser('audit-runs');r.add_argument('--root',required=True)
    for cmd in (n,g,s,r,m,h): cmd.add_argument('--output',required=True)
    a=p.parse_args()
    if a.action=='natural': result=natural(a.predictions,a.labels,a.split)
    elif a.action=='small-gate': result=small_gate(a.report,a.visual_review_complete)
    elif a.action=='annotation-audit': result=annotation_audit(a.first,a.second,a.adjudicated,a.split)
    elif a.action=='compare-ms': result=multiscale_comparison(a.base,a.multiscale)
    elif a.action=='audit-runs': result=audit_runs(a.root)
    else: result=aggregate(a.reports)
    dump(a.output,result)
    if a.action=='aggregate':
        with Path(a.output).with_suffix('.csv').open('w') as f:
            w=csv.writer(f);w.writerow(['variant','section','metric','mean','std','n','complete'])
            for name,row in result.items():
                for section,metrics in row['summary'].items():
                    for metric,stats in metrics.items(): w.writerow([name,section,metric,stats['mean'],stats['std'],stats['n'],row['complete']])

if __name__=='__main__': main()
