"""Offline synthetic reference; no hardware, dataset IO or user project imports."""
from dataclasses import dataclass
from math import dist, isfinite
from fractions import Fraction

@dataclass(frozen=True)
class Stream:
    sensor: str
    capture_run: str      # independent raw stream provenance, not file name
    clock: str

@dataclass(frozen=True)
class Clock:
    domain: str
    common_epoch: str
    pivot_us: int
    common_pivot_us: int
    drift_ppm: int
    uncertainty_us: int
    valid_local_us: tuple[int, int]
    def capture_bounds(self, ts):
        if not self.valid_local_us[0] <= ts <= self.valid_local_us[1]:
            raise ValueError("unvalidated capture time")
        v = self.common_pivot_us + (ts-self.pivot_us)*Fraction(1_000_000+self.drift_ppm, 1_000_000)
        return (v-self.uncertainty_us, v+self.uncertainty_us)

@dataclass(frozen=True)
class Detection:
    key: str
    xy: tuple[float, float]

@dataclass(frozen=True)
class Frame:
    stream: Stream
    capture_us: int
    arrival_us: int       # receiver-stamped in common_epoch
    common_epoch: str
    coordinate_frame: str
    unit: str
    detections: tuple[Detection, ...]

@dataclass(frozen=True)
class Alignment:
    from_frame: str
    to_frame: str
    c: float
    s: float
    tx: float
    ty: float
    anchors: tuple[tuple[tuple[float, float], tuple[float, float]], ...]
    def apply(self, xy):
        x,y=xy
        return (self.c*x-self.s*y+self.tx,self.s*x+self.c*y+self.ty)
    def validated(self):
        def triangle(points):
            a,b,c=points
            return abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])) > 0.1
        return (all(isfinite(v) for v in (self.c,self.s,self.tx,self.ty))
            and abs(self.c**2+self.s**2-1)<1e-9 and len(self.anchors)==3
            and all(len(a)==len(b)==2 and all(isfinite(v) for v in (*a,*b)) for a,b in self.anchors)
            and all(triangle([a[i] for a in self.anchors]) for i in (0,1))
            and all(dist(self.apply(a),b)<=0.15 for a,b in self.anchors))

class FusionContract:
    def __init__(self, camera, radar, camera_clock, radar_clock, alignment,
                 max_age_us=40_000, gate_m=0.75, min_margin_m=0.10):
        # Manifest attestation is upstream: distinct strings alone do not prove independent hardware.
        if any(not x or not y or x == y for x,y in zip(vars(camera).values(),vars(radar).values())):
            raise ValueError("streams must have distinct provenance, hardware IDs and raw clocks")
        for stream, clock in ((camera,camera_clock),(radar,radar_clock)):
            if (stream.clock != clock.domain or not clock.common_epoch or
                any(type(v) is not int for v in (clock.pivot_us,clock.common_pivot_us,clock.drift_ppm,
                    clock.uncertainty_us,*clock.valid_local_us)) or abs(clock.drift_ppm)>1000 or
                clock.uncertainty_us < 0 or clock.valid_local_us[0] >= clock.valid_local_us[1]):
                raise ValueError("invalid clock manifest")
        if camera_clock.common_epoch != radar_clock.common_epoch:
            raise ValueError("capture and receiver clocks must share a defined origin")
        if alignment.from_frame == alignment.to_frame or not alignment.validated():
            raise ValueError("independent anchors reject metric alignment")
        if type(max_age_us) is not int or max_age_us<1 or not isfinite(gate_m) or gate_m<=0 or not isfinite(min_margin_m) or min_margin_m<=0:
            raise ValueError("bad threshold")
        self.camera,self.radar=camera,radar
        self.cc,self.rc=camera_clock,radar_clock
        self.a=alignment
        self.age,self.gate,self.margin=max_age_us,gate_m,min_margin_m

    def frame_bounds(self, frame, stream, clock, frame_id, cutoff):
        if (not isinstance(frame, Frame) or frame.stream!=stream or frame.coordinate_frame!=frame_id or frame.unit!="m" or
            frame.common_epoch!=clock.common_epoch or type(frame.capture_us) is not int or
            type(frame.arrival_us) is not int or frame.arrival_us>cutoff):
            return None
        try:
            bounds=clock.capture_bounds(frame.capture_us)
        except ValueError:
            return None
        if bounds[1]>frame.arrival_us:
            return None
        return bounds

    @staticmethod
    def detection_fields(frame):
        points=frame.detections
        if not isinstance(points, tuple):
            return False
        keys=set()
        for d in points:
            if (not isinstance(d, Detection) or not isinstance(d.key,str) or
                not d.key.strip() or d.key in keys or
                not isinstance(d.xy,(tuple,list)) or len(d.xy)!=2):
                return False
            try:
                if not all(type(v) in (float,int) and isfinite(v) for v in d.xy):
                    return False
            except OverflowError:
                return False
            keys.add(d.key)
        return True

    def associate(self, camera, packets, decision_us):
        if type(decision_us) is not int:
            raise ValueError("decision time must be common integer microseconds")
        cb=self.frame_bounds(camera,self.camera,self.cc,self.a.to_frame,decision_us)
        if cb is None or not self.detection_fields(camera):
            return {"status":"invalid_camera","matches":[]}
        eligible=[]
        try:
            packet_iter=iter(packets)
        except TypeError:
            packet_iter=iter(())
        for p in packet_iter:
            rb=self.frame_bounds(p,self.radar,self.rc,self.a.from_frame,decision_us)
            if rb is not None and rb[1]<=cb[0] and cb[1]-rb[0]<=self.age:
                eligible.append((rb[1],p))
        if not eligible:
            return {"status":"camera_only_no_eligible_radar","matches":[]}
        latest=max(ts for ts,_ in eligible)
        candidates=[p for ts,p in eligible if ts==latest]
        # Packet duplication must not silently select an arbitrary payload.
        p=candidates[0]
        if (not all(self.detection_fields(c) for c in candidates)
            or any(c.detections!=p.detections for c in candidates[1:])):
            return {"status":"camera_only_invalid_radar","matches":[]}
        corners={d.key:self.a.apply(d.xy) for d in p.detections}
        def choose(options):
            ordered=sorted(options)
            return (ordered[0][1] if ordered and ordered[0][0]<=self.gate
                    and (len(ordered)==1 or ordered[1][0]-ordered[0][0]>=self.margin) else None)
        forward={c.key:choose((dist(c.xy,xy),key) for key,xy in corners.items())
                 for c in camera.detections}
        backward={key:choose((dist(xy,c.xy),c.key) for c in camera.detections)
                  for key,xy in corners.items()}
        out=sorted([c,r] for c,r in forward.items() if r is not None and backward[r]==c)
        return {"status":"associated" if out else "camera_only_no_safe_match","matches":out}
