"""Count causal shadow candidates and their incremental visible-vehicle matches.

The prediction function has no label argument. The association audit is offline.
Dependencies: Python 3.10+ and SciPy. No detector, checkpoint, or GPU required.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from scipy.optimize import linear_sum_assignment

MOTOR = {"Car", "Van", "Truck", "Bus"}
LINK = 0.5
EVAL = 0.4

def iou(a, b):
    inter = max(0., min(a[2], b[2])-max(a[0], b[0])) * max(0., min(a[3], b[3])-max(a[1], b[1]))
    aa = (a[2]-a[0])*(a[3]-a[1])
    bb = (b[2]-b[0])*(b[3]-b[1])
    return inter / max(1., aa+bb-inter)

def match(preds, truth):
    """Maximize summed overlap, then filter at the fixed gate."""
    if not preds or not truth:
        return []
    costs = [[1.-iou(p["box"], t["box"]) for t in truth] for p in preds]
    aa, bb = linear_sum_assignment(costs)
    return [(int(a), int(b)) for a,b in zip(aa,bb) if iou(preds[a]["box"], truth[b]["box"])>=EVAL]

def origins(timestamps, inputs):
    if len(timestamps)!=len(inputs) or any(b<=a for a,b in zip(timestamps,timestamps[1:])):
        raise ValueError("Expected one chronological camera sequence with measured timestamps")
    prev = []
    result = []
    for t, frame in zip(timestamps, inputs):
        if frame is None:
            result.append([])
            prev = []
            continue
        raw = [r for r in frame["raw"] if r.get("p") is not None]
        choices = []
        for u, old in enumerate(prev):
            for v, now in enumerate(raw):
                ov = iou(old["box"], now["box"])
                if ov>=LINK: choices.append((-ov,u,v))
        used = set()
        owner = {}
        for _,u,v in sorted(choices):
            if u not in used and v not in owner:
                owner[v]=u
                used.add(u)
        curr = []
        for j,r in enumerate(raw):
            past = prev[owner[j]]["history"] if j in owner else []
            curr.append({**r, "history":[a for a in past if t-a[0]<=1_000_000]+[(t, r["p"])]})
        result.append([r for r in curr if r["score"]<0.25 and len(r["history"])>=6 and
                       all(iou(r["box"], live["box"])<LINK for live in frame["tracks"])])
        prev=curr
    return result

def scan(frames):
    # Deliberately separate observation from reference here.
    issued=origins([f["time_us"] for f in frames], [f["frontend"] for f in frames])
    counts=Counter()
    outcomes=Counter()
    visible_ids=set()
    incremental_ids=Counter()
    for f, shadows in zip(frames, issued):
        if f["frontend"] is None: continue
        ls=f["labels"]
        visible=[r for r in ls if r["motor"] and r["visible"]]
        base=[r for r in f["frontend"]["tracks"] if r.get("p") is not None]
        bp=match(base,visible)
        assigned={b for _,b in bp}
        visible_ids.update(visible[b]["id"] for b in assigned)
        remain=[r for b,r in enumerate(visible) if b not in assigned]
        sp=match(shadows,remain)
        counts.update(frames=1,visible_vehicle=len(visible),base_output=len(base),base_match=len(bp),
                      shadow_origin=len(shadows),frames_with_shadow=int(bool(shadows)),
                      unmatched_before=len(remain),incremental_match=len(sp),unmatched_after=len(remain)-len(sp))
        si={a:b for a,b in sp}
        for a,s in enumerate(shadows):
            if a in si:
                incremental_ids[remain[si[a]]["id"]]+=1
                outcomes["incremental_visible_match"]+=1
            elif any(iou(s["box"],r["box"])>=EVAL for r in visible):
                outcomes["overlaps_already_matched_or_conflicted_visible"]+=1
            elif any(iou(s["box"],r["box"])>=EVAL for r in ls if r["motor"] and not r["visible"]):
                outcomes["overlaps_occluded_or_truncated_vehicle"]+=1
            elif any(iou(s["box"],r["box"])>=EVAL for r in ls if not r["motor"]):
                outcomes["overlaps_different_label_class"]+=1
            else:
                outcomes["no_annotated_box_at_gate"]+=1
    return {"matching":dict(counts),"shadow_outcome":dict(outcomes),
       "track_repetition":{"distinct_matched_baseline":len(visible_ids),
           "distinct_matched_incremental":len(incremental_ids),
           "distinct_incremental_not_matched_baseline_anywhere":len(set(incremental_ids)-visible_ids),
           "max_repeated_incremental_origin_rows_one_id":max(incremental_ids.values(),default=0)}}

def dair_frames(root, frontfile):
    """Read published infrastructure camera-time labels and a LOCAL detector cache."""
    read=lambda p:json.loads(p.read_text(encoding="utf-8"))
    info=sorted(read(root/"data_info.json"),key=lambda r:int(r["image_timestamp"]))
    cache=read(frontfile)
    if not info or not cache or len(cache)>len(info) or len({(r["sequence_id"],r["camera_id"]) for r in info})!=1:
        raise ValueError("Require one nonempty sequence/camera and an aligned cache prefix")
    frames=[]
    for meta,out in zip(info,cache):
        ls=[]
        for row in read(root/meta["label_camera_std_path"]):
            pos=row.get("3d_location") or {}
            try: finite=all(math.isfinite(float(pos[k])) for k in "xyz")
            except (TypeError,ValueError,KeyError): finite=False
            ls.append(dict(id=row["track_id"],motor=row["type"] in MOTOR,
                visible=row.get("truncated_state")==0 and row.get("occluded_state")==0 and finite,
                box=[float(row["2d_box"][k]) for k in ("xmin","ymin","xmax","ymax")]))
        frames.append(dict(time_us=int(meta["image_timestamp"]),frontend=out,labels=ls))
    return frames

def selftest():
    fs=[]
    for i in range(9):
        r={"box":[20,20,30,30],"score":.2,"p":[10,5]}
        gt={"box":r["box"],"id":"demo","motor":True,"visible":True}
        fs.append({"time_us":100000*i,"frontend":{"raw":[r],"tracks":[]},"labels":[gt]})
    assert scan(fs)["matching"]["incremental_match"]==4
    fs[-1]["frontend"]["tracks"]=[r]
    assert scan(fs)["matching"]["incremental_match"]==3
    assert scan(fs)["matching"]["base_match"]==1
    assert origins([f["time_us"] for f in fs],[f["frontend"] for f in fs])[:7]==origins(
        [f["time_us"] for f in fs],[f["frontend"] for f in fs[:7]]+[None,None])[:7]
    fs[6]["labels"]=[]
    assert scan(fs)["shadow_outcome"]["no_annotated_box_at_gate"]==1
    return "5 synthetic checks passed"

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test",action="store_true")
    g.add_argument("--frames",type=Path,help="Normalized JSON array for one sequence")
    g.add_argument("--dair",type=Path,help="One official infrastructure-side example directory")
    p.add_argument("--frontend",type=Path,help="Frame-index-aligned, local detector/ByteTrack cache for --dair")
    args=p.parse_args()
    if bool(args.dair)!=bool(args.frontend):p.error("--dair and --frontend must be provided together")
    if args.self_test: print(selftest())
    else:
        fs=dair_frames(args.dair,args.frontend) if args.dair else json.loads(args.frames.read_text())
        print(json.dumps(scan(fs),indent=2,sort_keys=True))
