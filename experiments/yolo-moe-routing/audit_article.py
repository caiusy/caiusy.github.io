"""Recompute article contrasts (AP points), without treating aggregate AP as image samples."""
import argparse,csv,hashlib,json,statistics as st
from pathlib import Path
def audit(d):
    sha={}; out={}
    def load(n):
        f=d/n;sha[n]=hashlib.sha256(f.read_bytes()).hexdigest()
        return json.loads(f.read_text(encoding='utf-8-sig')) if n.endswith('.json') else list(csv.DictReader(f.read_text(encoding='utf-8-sig').splitlines()))
    def delta(x,y):return [(a-b)*100 for a,b in zip(x,y)]
    def scored(v):return dict(person=v[0],bicycle=v[1],car=v[2],mean=st.mean(v))
    frozen=load('traffic-routing-resolution.json');ref=load('traffic-matched-640.json');V=load('traffic-versions.csv')
    def row(model,split):return next(x for x in V if x['来源']=='scores.json' and x['模型']==model and x['划分']==split)
    cols=['行人AP','自行车AP','汽车AP']
    for split in ['val','test']:
        a,b=row('classgate-warm',split),row('classgate-static-warm',split)
        out[f'416_training_recipe_dynamic_minus_static_{split}']=scored([float(a[c])-float(b[c]) for c in cols])
        out[f'640_training_recipe_dynamic_minus_static_{split}']=scored(delta(ref['classgate-warm'][split],ref['classgate-static-warm'][split]))
    for size in (416,640):
        A={tuple(c['mask']):c['val'] for c in frozen['candidates'] if c['size']==size}
        out[f'{size}_same_checkpoint_real_minus_mask000_val']=scored(delta(A[(1,1,1)],A[(0,0,0)]))
    out['res_x_recipe_interaction_test_points']=out['640_training_recipe_dynamic_minus_static_test']['mean']-out['416_training_recipe_dynamic_minus_static_test']['mean']
    heads={r['model']:r for r in load('head-summary.csv')}
    out['two_class_dynamic_minus_static']={k:float(heads['classgate-v1'][k])-float(heads['classgate-static'][k]) for k in ['person','car','mean']}
    bod=load('backbone-sparse.json'); out['dense_minus_identity_single_image']=dict(AP=(bod['dense']['AP']-bod['baseline']['AP'])*100,p50_ms=bod['dense']['p50_ms']-bod['baseline']['p50_ms'])
    out['top2_minus_dense_single_image']=dict(AP=(bod['top2']['AP']-bod['dense']['AP'])*100,p50_ms=bod['top2']['p50_ms']-bod['dense']['p50_ms'])
    return {'input_sha256':sha,'contrasts':out}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('assets',type=Path);a=p.parse_args();print(json.dumps(audit(a.assets),ensure_ascii=False,indent=2))
