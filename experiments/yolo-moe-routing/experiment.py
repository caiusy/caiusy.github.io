#!/usr/bin/env python3
"""Controlled ES-MoE gate interventions for the official YOLO-Master 26.02 N checkpoint."""
import argparse,contextlib,hashlib,importlib,io,json,math,re,zipfile
from collections import Counter
from pathlib import Path
import cv2,numpy as np,torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.ops import nms
PT_SHA='29e1b93f09b16c8cf7c402f36dcaafc19d4812155631ed45b769e941e4c88c32'
DATA_SHA='9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2'
def load_model(pt):
    assert hashlib.sha256(pt.read_bytes()).hexdigest()==PT_SHA,'Unexpected checkpoint'
    # Pinned digest + explicit trusted class list; no unrestricted pickle.load.
    groups={'ultralytics.nn.tasks':'DetectionModel','torch.nn.modules.container':'Sequential ModuleList','ultralytics.nn.modules.conv':'Conv Concat DWConv','torch.nn.modules.conv':'Conv2d','torch.nn.modules.batchnorm':'BatchNorm2d','torch.nn.modules.activation':'SiLU','ultralytics.nn.modules.block':'C3k2 Bottleneck A2C2f ABlock AAttn C3k DFL','ultralytics.nn.modules.moe.modules':'ES_MOE','ultralytics.nn.modules.moe.routers':'DynamicRoutingLayer','torch.nn.modules.pooling':'AdaptiveAvgPool2d','ultralytics.nn.modules.moe.experts':'EfficientExpertGroup DepthwiseSeparableConv','torch.nn.modules.linear':'Identity','torch.nn.modules.upsampling':'Upsample','ultralytics.nn.modules.head':'Detect'}
    approved=[getattr(importlib.import_module(module),name) for module,names in groups.items() for name in names.split()]
    with torch.serialization.safe_globals(approved+[set,torch.Size]):
        return torch.load(pt,map_location='cpu',weights_only=True)['model'].float().eval()
def split_site(name):return 'Fudan' if name.startswith('Fudan') else 'Penn'
def get_data(z,sz):
    names=sorted(Path(p).stem for p in z.namelist() if '/PNGImages/' in p and p.endswith('.png'))
    assert len(names)==170
    cal=set(k for site in ('Fudan','Penn') for k in sorted([n for n in names if split_site(n)==site],key=lambda x:hashlib.sha256(('cal:v1:'+x).encode()).hexdigest())[:16])
    hold=[n for n in names if n not in cal]
    inputs={};transform={}; infos=[]; anns=[]
    for i,n in enumerate(names):
        im=np.asarray(Image.open(io.BytesIO(z.read(f'PennFudanPed/PNGImages/{n}.png'))).convert('RGB')); h,w=im.shape[:2]
        f=min(sz/h,sz/w); nw,nh=round(w*f),round(h*f); l,t=(sz-nw)//2,(sz-nh)//2
        arr=np.full((sz,sz,3),114,np.uint8);arr[t:t+nh,l:l+nw]=cv2.resize(im,(nw,nh),interpolation=cv2.INTER_LINEAR)
        inputs[n]=torch.from_numpy(arr.transpose(2,0,1).copy());transform[n]=(nw/w,nh/h,l,t,w,h)
        infos.append(dict(id=i+1,file_name=n+'.png',width=w,height=h))
        gt=z.read(f'PennFudanPed/Annotation/{n}.txt').decode('latin-1'); boxes=re.findall(r'^Bounding box for object.*? : \((\d+),\s*(\d+)\) - \((\d+),\s*(\d+)\)',gt,re.M)
        assert len(boxes)==int(re.search(r'Objects with ground truth : (\d+)',gt).group(1))
        for a,b,c,d in boxes:
            x,y,X,Y=int(a)-1,int(b)-1,int(c),int(d)
            anns.append(dict(id=len(anns)+1,image_id=i+1,category_id=1,bbox=[x,y,X-x,Y-y],area=(X-x)*(Y-y),iscrowd=0))
    return names,cal,hold,inputs,transform,dict(images=infos,annotations=anns,categories=[dict(id=1,name='person')],info={})
def decode(pred,geo,imgid):
    # Exactly one target class; discard non-person score channels before NMS for every condition.
    vals=pred[4]; mask=vals>.001; vals=vals[mask]; centers=pred[:4,mask].T
    xyxy=torch.cat([centers[:,:2]-centers[:,2:]/2,centers[:,:2]+centers[:,2:]/2],1)
    keep=nms(xyxy,vals,.7)[:100]; xyxy=xyxy[keep].clone();fx,fy,l,t,w,h=geo
    xyxy[:,::2]=((xyxy[:,::2]-l)/fx).clamp(0,w);xyxy[:,1::2]=((xyxy[:,1::2]-t)/fy).clamp(0,h)
    return [dict(image_id=imgid,category_id=1,bbox=[a,b,X-a,Y-b],score=float(s)) for (a,b,X,Y),s in zip(xyxy.tolist(),vals[keep]) if X>a and Y>b]
def evals(gt,preds,ids):
    with contextlib.redirect_stdout(io.StringIO()):
        c=COCO();c.dataset=gt;c.createIndex(); d=c.loadRes(preds);e=COCOeval(c,d,'bbox');e.params.imgIds=ids;e.evaluate();e.accumulate();e.summarize()
    return e
def bootstrap_material(e):
    return {x['image_id']:(np.asarray(x['dtScores']),np.asarray(x['dtMatches'])>0,np.asarray(x['dtIgnore']),int((np.asarray(x['gtIgnore'])==0).sum())) for x in e.evalImgs if x and x['aRng']==e.params.areaRng[0]}
def calc(tab,ids):
    entries=[tab[i] for i in ids]; scores=np.concatenate([v[0] for v in entries]); order=np.argsort(-scores,kind='stable'); total=sum(v[3] for v in entries)
    m=np.concatenate([v[1] for v in entries],axis=1)[:,order]; ign=np.concatenate([v[2] for v in entries],axis=1)[:,order]
    tp=np.cumsum(m & ~ign,axis=1);fp=np.cumsum(~m & ~ign,axis=1);prec=tp/np.maximum(1,tp+fp); prec=np.maximum.accumulate(prec[:,::-1],axis=1)[:,::-1]
    rs=np.linspace(0,1,101);vals=[]
    for t in range(len(tp)):
        ii=np.searchsorted(tp[t]/total,rs);vals.append(np.mean(np.r_[prec[t],0.0][ii]))
    return np.mean(vals)*100
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--size',type=int,default=416);p.add_argument('--threads',type=int,default=3);p.add_argument('--bootstrap',type=int,default=500);args=p.parse_args()
    args.out.mkdir(parents=True,exist_ok=True); assert hashlib.sha256(args.dataset.read_bytes()).hexdigest()==DATA_SHA
    torch.set_num_threads(args.threads);cv2.setNumThreads(0);model=load_model(args.checkpoint);layers={x.i:x for x in model.model if type(x).__name__=='ES_MOE'};assert list(layers)==[3,6,9,12] and all(not x.routing.use_top_k for x in layers.values())
    names,cal,hold,inputs,geo,gt=get_data(zipfile.ZipFile(args.dataset),args.size); ids={n:i+1 for i,n in enumerate(names)}
    route={}; preds={}; hooks=[]; state={'mode':'natural','name':None}; means={}; donors={}
    for layer,m in layers.items():
        def hook(mod,inp,out,layer=layer):
            n=state['name'];mode=state['mode']
            vec=out[0,:,0,0].clone(); assert out.shape[0]==1 and torch.allclose(vec.sum(),torch.tensor(1.),atol=1e-5)
            if mode=='natural':route.setdefault(n,{})[layer]=vec;return out
            if mode=='self':v=route[n][layer]
            elif mode=='mean':v=means[layer]
            elif mode=='uniform':v=torch.full_like(vec,1/len(vec))
            elif mode.startswith('donor'):v=route[donors[mode][n]][layer]
            else:raise ValueError(mode)
            return v.reshape(1,-1,1,1).expand_as(out)
        hooks.append(m.routing.register_forward_hook(hook))
    for seed in (19,47,83):
        rng=np.random.default_rng(seed);mp={};key=f'donor{seed}'
        for site in ('Penn','Fudan'):
            arr=rng.permutation([n for n in hold if split_site(n)==site]).tolist()
            mp.update(dict(zip(arr,arr[1:]+arr[:1])))
        assert set(mp)==set(mp.values())==set(hold) and all(k!=v for k,v in mp.items());donors[key]=mp
    modes=['natural','self','mean','uniform',*donors]
    with torch.inference_mode():
        for mode in modes:
            state['mode']=mode;results=[]
            for n in (names if mode=='natural' else hold):
                state['name']=n;img=inputs[n].unsqueeze(0).float().div(255);out=model(img)[0][0]
                if n not in cal:results+=decode(out,geo[n],ids[n])
            preds[mode]=results
            if mode=='natural':
                means={layer:torch.stack([route[n][layer] for n in sorted(cal)]).mean(0) for layer in layers}
            if mode=='self':assert results==preds['natural'],'Self-replayed routes do not recover predictions'
            print(mode,len(results),flush=True)
    for h in hooks:h.remove()
    held=[ids[n] for n in hold]; tabs={};metrics={}
    for key,pr in preds.items():
        e=evals(gt,pr,held);tabs[key]=bootstrap_material(e);metrics[key]=dict(AP=float(e.stats[0])*100,AP50=float(e.stats[1])*100,AP75=float(e.stats[2])*100)
        assert abs(calc(tabs[key],held)-metrics[key]['AP'])<1e-8
        for site in ('Penn','Fudan'):
            ss=[ids[n] for n in hold if split_site(n)==site];metrics[key][f'AP_{site}']=calc(tabs[key],ss)
    print(json.dumps(metrics,indent=2),flush=True)
    rng=np.random.default_rng(207); draws={'mean':[],'uniform':[],'donor_avg':[]}
    for b in range(args.bootstrap):
        idx=[i for site in ('Fudan','Penn') for i in rng.choice([ids[n] for n in hold if split_site(n)==site],size=sum(split_site(n)==site for n in hold),replace=True)]
        v={k:calc(tabs[k],idx) for k in ['natural','mean','uniform',*donors]};draws['mean'].append(v['natural']-v['mean']);draws['uniform'].append(v['natural']-v['uniform']);draws['donor_avg'].append(v['natural']-np.mean([v[k] for k in donors]))
    out=dict(preprocessing_size=args.size,calibration_count=len(cal),held_images=len(hold),ground_truth_boxes=sum(a['image_id'] in set(held) for a in gt['annotations']),all_gt_boxes=len(gt['annotations']),all_metrics=metrics,ci={k:np.percentile(v,[2.5,97.5]).tolist() for k,v in draws.items()},bootstrap=args.bootstrap,calibration_mean={k:v.tolist() for k,v in means.items()},gate_sd={l:torch.stack([route[n][l] for n in hold]).std(0).tolist() for l in layers},split_counts={site:sum(split_site(n)==site for n in hold) for site in ('Penn','Fudan')})
    (args.out/'summary.json').write_text(json.dumps(out,indent=2));(args.out/'splits-and-donors.json').write_text(json.dumps(dict(calibration=sorted(cal),held=hold,donors=donors),indent=2)); (args.out/'routes.json').write_text(json.dumps({n:{i:v.tolist() for i,v in d.items()} for n,d in route.items()}))
    print(json.dumps(out['ci']),flush=True)
if __name__=='__main__':main()
