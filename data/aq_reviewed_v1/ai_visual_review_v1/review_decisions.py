import json,hashlib,math
from pathlib import Path
root=Path(__file__).parent
rows=json.loads((root/'selected.json').read_text())
mapping=json.loads(Path('data/occlusion/body_region_map.json').read_text())
# Manually reviewed normalized evidence boxes in the original full-image panels.
# H: hat/helmet evidence; U: sleeve evidence; L: trouser/short/skirt extent; S: footwear.
decisions={
0:{'H':[.40,0,.79,.20],'U':[.03,.16,.94,.57],'L':[.16,.54,.90,.94],'S':[.12,.88,.85,1]},
1:{'H':[.18,0,.53,.22],'U':[0,.15,1,.63],'L':[.28,.58,.78,.94]},
3:{'H':[.28,0,.87,.23],'U':[.02,.17,1,.60],'L':[.21,.56,.85,.96]},
5:{'U':[.04,.24,1,.91]},
7:{'H':[.34,0,.72,.22],'U':[.20,.16,1,.55],'L':[.29,.51,.79,.78],'S':[.18,.84,.63,1]},
8:{'L':[.04,.51,.86,.96]},
9:{'H':[.03,0,.63,.27],'U':[.03,.19,1,.80]},
11:{'H':[.26,0,.83,.23],'U':[.01,.15,.99,.63],'L':[.05,.57,.93,.98]},
12:{'H':[.45,0,.83,.19],'U':[.17,.13,.86,.56],'L':[.03,.49,.87,.94],'S':[0,.91,.99,1]},
13:{'H':[.36,0,.92,.24],'U':[.20,.16,.97,.54],'L':[.17,.47,.88,.71],'S':[.13,.82,.70,1]},
14:{'U':[.06,.12,.96,.58],'L':[.13,.54,.95,.84]},
16:{'L':[.16,.47,.80,.96]},
21:{'H':[.13,0,.73,.29],'U':[.03,.23,1,.72],'L':[.06,.66,.70,.98]},
23:{'H':[.09,0,.58,.23],'L':[.17,.53,.87,.81]},
24:{'H':[.12,.03,.64,.24],'U':[.29,.17,.98,.66]},
26:{'H':[.37,0,.77,.19],'U':[.03,.14,.99,.55],'L':[.18,.51,.90,.94]},
27:{'H':[.44,0,.98,.32],'U':[.33,.23,.98,.67]},
28:{'H':[.22,0,.70,.24],'L':[.10,.48,.86,.94]},
30:{'H':[.38,0,.91,.23],'L':[.21,.48,.86,.94]},
32:{'H':[.37,.13,.85,.45]},
34:{'H':[0,0,.43,.23],'U':[.01,.15,.84,.56]},
35:{'L':[.02,.16,.78,.70],'S':[.05,.85,.78,1]},
37:{'U':[.05,.13,.89,.57],'L':[.19,.53,.80,.78]},
38:{'L':[.12,.45,1,.94]},
42:{'H':[.37,0,.87,.27]},
44:{'H':[.16,0,.71,.27],'U':[.03,.18,1,.67]},
46:{'H':[.52,0,.83,.24],'U':[.05,.16,1,.59],'L':[.21,.55,.89,.98]},
}
groups={'H':('head',['Hat','Helmet']),'U':('upper',['Short sleeves','Long sleeves']),'L':('lower',['Trousers','Shorts','Long skirt','Short skirt']),'S':('shoes',['Leather shoes','Casual shoes','Boots','Sandals','Other shoes'])}
result=[]
for idx,row in enumerate(rows):
 w,h=row['size'];regions={r:dict(box=None,geometry='uncertain',attributes={a:'uncertain' for a,v in mapping.items() if v==r}) for r in ['head','upper','lower','shoes']}
 for group,box in decisions.get(idx,{}).items():
  region,attrs=groups[group];b=[max(0,math.floor(box[0]*w)),max(0,math.floor(box[1]*h)),min(w,math.ceil(box[2]*w)),min(h,math.ceil(box[3]*h))]
  regions[region]['box']=b;regions[region]['geometry']='valid'
  for a in attrs:regions[region]['attributes'][a]='visible'
 result.append(dict(source_id=row['source_id'],partition=row['partition'],source_sha256=row['source_sha256'],state='reviewed',reviewer='codex_visual_review_20261120',label_origin='AI_visual_review',review_index=idx,review_image=f'sheet_{idx//8:02d}.jpg',regions=regions,note='Only listed attributes have readable evidence. Other attributes uncertain due to occlusion, crop, blur, pose or insufficient reviewed evidence. Single AI reviewer; no independent human agreement claim.'))
pkl=Path('data/aq_reviewed_v1/dataset_random_dedup_v1.pkl')
print('pkl exists',pkl.exists())
output=dict(schema='aq.evidence_review.v1',split_sha256=hashlib.sha256(pkl.read_bytes()).hexdigest() if pkl.exists() else '',label_origin='AI_visual_review',approval_scope='diagnostic_pilot_only_not_full_matrix',independent_reviewers=1,records=result)
(root/'reviews.json').write_text(json.dumps(output,indent=2))
print('reviewed',len(result),'with eligible evidence',len(decisions))
