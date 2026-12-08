"""Secondary analysis: actual constant-router replacement and one-layer perturbations."""
import argparse,json,zipfile,time
from pathlib import Path
import numpy as np,torch
from experiment import get_data,load_model,decode,evals,bootstrap_material,calc,split_site,DATA_SHA
import hashlib
from torch import nn
class Constant(nn.Module):
    def __init__(self,v):super().__init__();self.register_buffer('v',torch.tensor(v,dtype=torch.float32).reshape(1,-1,1,1))
    def forward(self,x):return self.v.expand(x.shape[0],-1,x.shape[2],x.shape[3])
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--threads',type=int,default=3);a=p.parse_args()
    S=json.loads((a.out/'summary.json').read_text());assert hashlib.sha256(a.dataset.read_bytes()).hexdigest()==DATA_SHA
    torch.set_num_threads(a.threads);m=load_model(a.checkpoint);layers={x.i:x for x in m.model if type(x).__name__=='ES_MOE'};old={i:x.routing for i,x in layers.items()}
    names,cal,hold,imgs,geo,gt=get_data(zipfile.ZipFile(a.dataset),S['preprocessing_size']); ids={n:i+1 for i,n in enumerate(names)};held=[ids[n] for n in hold]
    arms=['real','fixed',*[f'uniform_{i}' for i in layers]]
    def setup(arm):
        for i,x in layers.items():
            x.routing=Constant(S['calibration_mean'][str(i)]) if arm=='fixed' else Constant([1/3]*3) if arm==f'uniform_{i}' else old[i]
    scores={};tabs={};baseline_out={};raw={}
    with torch.inference_mode():
        for arm in arms:
            setup(arm);pr=[];raw[arm]=[]
            for n in hold:
                y=m(imgs[n][None].float()/255)[0][0]
                # Objective sanity check on the raw pre-NMS person confidence array.
                if arm=='real':baseline_out[n]=y[4].clone()
                raw[arm].append(float((y[4]-baseline_out[n]).abs().max()))
                pr+=decode(y,geo[n],ids[n])
            e=evals(gt,pr,held);scores[arm]=float(e.stats[0])*100;tabs[arm]=bootstrap_material(e);print(arm,scores[arm],flush=True)
    assert abs(scores['fixed']-S['all_metrics']['mean']['AP'])<1e-8 and abs(scores['real']-S['all_metrics']['natural']['AP'])<1e-8
    # Sensitivity only: sequence metadata not available. Treat contiguous numeric groups of 5 in each campus as pseudo-blocks.
    r=np.random.default_rng(405);siteblocks=[]
    for site in ('Penn','Fudan'):
        groups={}
        for n in hold:
            if split_site(n)==site:groups.setdefault((int(n[-5:])-1)//5,[]).append(ids[n])
        siteblocks.append(list(groups.values()))
    ds=[]
    for _ in range(500):
        ss=[i for groups in siteblocks for j in r.integers(0,len(groups),len(groups)) for i in groups[j]]
        ds.append(calc(tabs['real'],ss)-calc(tabs['fixed'],ss))
    out={'AP':scores,'max_abs_person_score_delta_over_anchors_per_image_median':{k:float(np.median(v)) for k,v in raw.items()},'pseudo_block_5_ci_real_minus_fixed':np.percentile(ds,[2.5,97.5]).tolist()}
    (a.out/'localize.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out),flush=True)
if __name__=='__main__':main()
