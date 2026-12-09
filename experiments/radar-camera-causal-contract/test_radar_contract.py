from dataclasses import replace
import random
import unittest
from radar_contract import Alignment, Clock, Detection, Frame, FusionContract, Stream

N=10_000_000
CAM=Stream('camera-01','recording-camera-01','camera-clock')
RAD=Stream('radar-01','recording-radar-01','radar-clock')
CC=Clock(CAM.clock,'recv-session',0,100_000,0,0,(0,20_000_000))
RC=Clock(RAD.clock,'recv-session',0,-90_000,0,0,(0,20_000_000))
A=Alignment('radar_ground','intersection_ground',0,1,10,20,
    (((0,0),(10,20)),((2,0),(10,22)),((0,3),(7,20))))
C=Frame(CAM,N-100_000,N+3_000,'recv-session','intersection_ground','m',
        (Detection('C1',(8.,21.)),Detection('C2',(4.,24.))))
R=Frame(RAD,N+90_000-10_000,N+2_000,'recv-session','radar_ground','m',
        (Detection('R1',(1.,2.)),Detection('R2',(4.,6.))))
DECISION=N+5_000

class Audit(unittest.TestCase):
    def setUp(self):
        self.f=FusionContract(CAM,RAD,CC,RC,A)
    def associate(self,*packets):
        return self.f.associate(C,packets,DECISION)
    def test_metric_nonidentity_and_distinct_clocks(self):
        self.assertEqual(self.associate(R),{'status':'associated','matches':[['C1','R1'],['C2','R2']]})
    def test_miss(self):
        self.assertEqual(self.associate()['status'],'camera_only_no_eligible_radar')
    def test_wrong_sensor_provenance_clock_and_units(self):
        wrong=(
          replace(R,stream=replace(RAD,sensor='different')),
          replace(R,stream=replace(RAD,capture_run='different')),
          replace(R,stream=replace(RAD,clock='different')),
          replace(R,common_epoch='reset-receiver'),
          replace(R,coordinate_frame='other_frame'),
          replace(R,unit='cm'))
        for frame in wrong:
            with self.subTest(frame=frame):
                self.assertEqual(self.associate(frame),self.associate())
    def test_shared_origin_identity_and_bad_calibration(self):
        for invalid in (replace(RAD,sensor=CAM.sensor),replace(RAD,capture_run=CAM.capture_run),
                        replace(RAD,clock=CAM.clock),replace(RAD,capture_run='')):
            with self.subTest(stream=invalid),self.assertRaises(ValueError):
                FusionContract(CAM,invalid,CC,RC,A)
        for bad in (replace(A,tx=10.16),replace(A,s=-1),replace(A,s=1.1),
                    replace(A,anchors=(A.anchors[0],)*3),replace(A,to_frame=A.from_frame)):
            with self.subTest(alignment=bad),self.assertRaises(ValueError):
                FusionContract(CAM,RAD,CC,RC,bad)
    def test_future_capture_and_late_arrival_do_not_change_prior_outputs(self):
        future=replace(R,capture_us=N+90_000+1,arrival_us=N+4_000)
        late=replace(R,capture_us=N+90_000,arrival_us=DECISION+1)
        rng=random.Random(7)
        for _ in range(100):
            d=(Detection('extreme',tuple(rng.uniform(-1000,1000) for _ in range(2))),)
            either=[replace(future,detections=d),replace(late,detections=d),R]
            rng.shuffle(either)
            self.assertEqual(self.associate(*either),self.associate(R))
    def test_packet_cannot_claim_capture_after_arrival(self):
        self.assertEqual(self.associate(replace(R,arrival_us=N-10_001)),self.associate())
    def test_both_boundary_rules_are_inclusive(self):
        old_limit=replace(R,capture_us=N+90_000-40_000)
        self.assertEqual(self.associate(old_limit),self.associate(R))
        self.assertEqual(self.associate(replace(old_limit,capture_us=old_limit.capture_us-1)),self.associate())
        simultaneous=replace(R,capture_us=N+90_000,arrival_us=DECISION)
        self.assertEqual(self.associate(simultaneous),self.associate(R))
    def test_uncertainty_window_is_conservative(self):
        f=FusionContract(CAM,RAD,replace(CC,uncertainty_us=300),replace(RC,uncertainty_us=300),A)
        for delta in (-599,-39_401):
            p=replace(R,capture_us=N+90_000+delta)
            self.assertEqual(f.associate(C,[p],DECISION)['status'],'camera_only_no_eligible_radar')
        for delta in (-600,-39_400):
            p=replace(R,capture_us=N+90_000+delta)
            self.assertEqual(f.associate(C,[p],DECISION)['status'],'associated')
    def test_drift_is_applied_and_validity_bounded(self):
        rc=replace(RC,drift_ppm=25,valid_local_us=(0,R.capture_us))
        self.assertEqual(rc.capture_bounds(R.capture_us)[0]-RC.capture_bounds(R.capture_us)[0],252)
        f=FusionContract(CAM,RAD,CC,rc,A)
        self.assertEqual(f.associate(C,[R],DECISION)['status'],'associated')
        self.assertEqual(f.associate(C,[replace(R,capture_us=R.capture_us+1)],DECISION)['status'],
                         'camera_only_no_eligible_radar')
    def test_wrong_alignment_with_valid_metadata_abstains(self):
        offset=replace(R,detections=(Detection('A',(10.,30.)),))
        self.assertEqual(self.associate(offset)['status'],'camera_only_no_safe_match')
    def test_tie_one_to_one(self):
        close=replace(R,detections=(Detection('A',(1.,2.)),Detection('B',(1.,2.))))
        self.assertEqual(self.associate(close)['matches'],[])
        ambiguity=replace(C,detections=(Detection('C1',(8.,21.)),Detection('C2',(8.,21.05))))
        self.assertEqual(self.f.associate(ambiguity,[R],DECISION)['matches'],[])
        two=replace(C,detections=(Detection('C1',(8.,21.)),Detection('C2',(8.,21.3))))
        self.assertEqual(self.f.associate(two,[R],DECISION)['matches'],[['C1','R1']])
    def test_conflicting_duplicate_and_nonfinite_are_fail_closed(self):
        conflict=replace(R,detections=(Detection('B',(1.,2.)),))
        self.assertEqual(self.associate(R,conflict)['status'],'camera_only_invalid_radar')
        self.assertEqual(self.associate(conflict,R)['status'],'camera_only_invalid_radar')
        self.assertEqual(self.associate(R,R), self.associate(R))
        bad=replace(R,detections=(Detection('B',(float('nan'),2.)),))
        self.assertEqual(self.associate(bad)['status'],'camera_only_invalid_radar')
    def test_malformed_detector_rows_fail_closed_for_both_streams(self):
        invalid=(
            None, "not a collection", ({"key":"id","xy":[1,2]},),
            (Detection([], (1,2)),), (Detection("  ", (1,2)),),
            (Detection("id",None),), (Detection("id",4),),
            (Detection("id","34"),), (Detection("id",(1,)),),
            (Detection("id",(1,None)),), (Detection("id",(1,True)),),
            (Detection("id",(1,10**1000)),),
        )
        for index,points in enumerate(invalid):
            with self.subTest(case=index):
                bad_r=replace(R,detections=points)
                self.assertEqual(self.associate(bad_r)['status'],'camera_only_invalid_radar')
                self.assertEqual(self.associate(R,bad_r)['status'],'camera_only_invalid_radar')
                self.assertEqual(self.f.associate(replace(C,detections=points),[R],DECISION)['status'],
                                 'invalid_camera')
    def test_missing_or_malformed_frame_envelopes(self):
        for packet_list in (None,33,[None],[{"stream":"radar-01"}]):
            self.assertEqual(self.f.associate(C,packet_list,DECISION),self.associate())
        self.assertEqual(self.associate(None,R),self.associate(R))
        self.assertEqual(self.f.associate(None,[R],DECISION)['status'],'invalid_camera')
    def test_camera_deadline_and_no_radar_does_not_change_camera(self):
        self.assertEqual(self.f.associate(C,[R],N+2000)['status'],'invalid_camera')
        before=C
        self.associate(R)
        self.assertEqual(C,before)

if __name__ == '__main__':
    unittest.main(verbosity=2)
