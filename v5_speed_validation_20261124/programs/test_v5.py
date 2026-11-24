"""四点身份、精确一对一分配、双向冲突和输出约定的独立测试。"""
import runtime_environment
import argparse
import copy
import itertools
import os
from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np
from common_v5 import IDENTITIES, NAMES, NUMBERS, unique_matching, dump_new, crop
from association_v4 import reference_queries, ellipse_polygon
from association_v5 import seed_markers, build_reference, region_candidates, combine_references, slice_prediction, simple_convex
from identity_geometry import identify_aircraft
from run_v5 import choose_references, choose_identity_references
from export_v5 import detail_row, draw_points
from verify_v5 import check_overlay


def marker(index, center, axes=(24, 24)):
    item = dict(id=index, center_top=list(center), ellipse_axes_px=list(axes), ellipse_angle_degrees=0,
                center_reliable=True, threshold=128, ellipse_residual=0, center_uncertainty_px=.05,
                measurement_method="synthetic_known_ellipse")
    item["white_contour_top"] = ellipse_polygon(item).tolist()
    item["quad_top"] = (np.asarray(center)+np.array([[-20,-20],[20,-20],[20,20],[-20,20]])).tolist()
    return item


def detection():
    positions = [(300,250),(700,250),(400,550),(600,550)]
    markers=[marker(i,p) for i,p in enumerate(positions)]
    return dict(camera="test_camera",frame=135,source="synthetic",markers=markers,
                identity=dict(ok=True,markers_by_identity=dict(zip(IDENTITIES,copy.deepcopy(markers)))))


def prediction(item):
    return dict(point_tracks_top=reference_queries(item).tolist(),point_visibility_logits=[1.]*17)


class MatchingTests(unittest.TestCase):
    def test_all_small_graphs_against_complete_enumeration(self):
        for bits in range(1<<12):
            edges={name:[candidate for candidate in range(3) if bits&(1<<(row*3+candidate))]
                   for row,name in enumerate(IDENTITIES)}
            best,solutions=-1,[]
            for assignment in itertools.product(*[[None]+edges[name] for name in IDENTITIES]):
                chosen=[v for v in assignment if v is not None]
                if len(set(chosen))!=len(chosen):continue
                if len(chosen)>best:best,solutions=len(chosen),[assignment]
                elif len(chosen)==best:solutions.append(assignment)
            expected={name:solutions[0][i] for i,name in enumerate(IDENTITIES)
                      if solutions[0][i] is not None and all(s[i]==solutions[0][i] for s in solutions)}
            actual=unique_matching(edges)
            self.assertEqual(actual["maximum_size"],best)
            self.assertEqual(actual["fixed"],expected)

    def test_two_identities_cannot_share_one_point(self):
        self.assertEqual(unique_matching({"main_left":[1],"main_right":[1]})["fixed"],{})

    def test_exclusion_resolves_a_complete_assignment(self):
        result=unique_matching({"main_left":[1,2],"main_right":[2]})
        self.assertEqual(result["fixed"],{"main_left":1,"main_right":2})

    def test_no_edges_means_no_coordinates(self):
        self.assertEqual(unique_matching({})["fixed"],{})

    def test_conflicting_references_are_rejected(self):
        a={n:[] for n in IDENTITIES};b=copy.deepcopy(a)
        a["tail_right"]=[3];b["tail_right"]=[7]
        result=combine_references([a,b])
        self.assertEqual(result["fixed"],{})
        self.assertEqual(result["reference_conflicts"],["tail_right"])

    def test_failed_reference_is_not_positive_contradiction(self):
        a={n:[] for n in IDENTITIES};b=copy.deepcopy(a);a["tail_left"]=[8]
        self.assertEqual(combine_references([a,b])["fixed"],{"tail_left":8})


class GeometryTests(unittest.TestCase):
    def test_four_physical_labels_under_rotation(self):
        original=detection()["markers"]
        for degrees in (0,90,180,270):
            angle=np.deg2rad(degrees)
            rotation=np.array([[np.cos(angle),-np.sin(angle)],[np.sin(angle),np.cos(angle)]])
            points=[(np.asarray(m["center_top"])-[500,400])@rotation.T+[500,400] for m in original]
            markers=[marker(i,p) for i,p in enumerate(points)]
            result=identify_aircraft(markers,np.full((1000,1000),255,np.uint8))
            self.assertTrue(result["ok"],result["reason"])
            self.assertEqual(result["identity_marker_ids"],dict(zip(IDENTITIES,range(4))))

    def test_three_markers_cannot_initialize(self):
        self.assertFalse(identify_aircraft(detection()["markers"][:3],np.full((1000,1000),255,np.uint8))["ok"])

    def test_four_seeds_map_by_regions_not_numeric_ids(self):
        d=detection()
        for i,item in enumerate(d["markers"]):item["id"]=100+i
        self.assertEqual([seed_markers(d)[n]["id"] for n in IDENTITIES],[100,101,102,103])

    def test_duplicate_measurement_rejects_only_affected_identity(self):
        d=detection();duplicate=copy.deepcopy(d["markers"][0]);duplicate["id"]=90;d["markers"].append(duplicate)
        self.assertNotIn("main_left",build_reference(d)["eligible_identities"])
        self.assertEqual(len(build_reference(d)["eligible_identities"]),3)

    def test_unreliable_tail_does_not_block_other_references(self):
        d=detection();d["markers"][3]["center_reliable"]=False
        self.assertEqual(build_reference(d)["eligible_identities"],["main_left","main_right","tail_left"])

    def test_all_unreliable_points_cannot_be_references(self):
        d=detection()
        for m in d["markers"]:m["center_reliable"]=False
        self.assertIsNone(build_reference(d))

    def test_missing_measurement_does_not_block_other_identities(self):
        d=detection();d["markers"].pop()
        self.assertEqual(set(seed_markers(d)),set(IDENTITIES[:3]))

    def test_complete_reference_contains_all_four(self):
        self.assertEqual(set(build_reference(detection())["markers_by_identity"]),set(IDENTITIES))


class RegionTests(unittest.TestCase):
    def test_exact_region_matches_only_its_measurement(self):
        d=detection();matches,_,_=region_candidates(d["markers"],prediction(d["markers"][2]))
        self.assertEqual([m["id"] for m in matches],[2])

    def test_equal_candidates_are_retained_for_global_assignment(self):
        d=detection();duplicate=copy.deepcopy(d["markers"][0]);duplicate["id"]=99;d["markers"].append(duplicate)
        matches,_,_=region_candidates(d["markers"],prediction(d["markers"][0]))
        self.assertEqual({m["id"] for m in matches},{0,99})

    def test_hidden_region_has_no_edges(self):
        d=detection();p=prediction(d["markers"][0]);p["point_visibility_logits"]=[-1.]*17
        self.assertEqual(region_candidates(d["markers"],p)[0],[])

    def test_folded_boundary_is_not_repaired(self):
        p=prediction(marker(0,(200,200)));p["point_tracks_top"][2],p["point_tracks_top"][9]=p["point_tracks_top"][9],p["point_tracks_top"][2]
        self.assertEqual(region_candidates([marker(0,(200,200))],p)[0],[])

    def test_touching_boundary_is_invalid(self):
        self.assertFalse(simple_convex([[0,0],[2,0],[1,1],[2,2],[0,2],[1,1]]))

    def test_perspective_ellipse_remains_valid(self):
        points=reference_queries(marker(0,(200,200),axes=(80,50)))
        h=np.array([[1,.2,25],[.1,.8,5],[.0008,.0003,1]])
        projected=np.column_stack((points,np.ones(len(points))))@h.T
        projected=projected[:,:2]/projected[:,2:]
        self.assertTrue(simple_convex(projected[1:]))

    def test_four_queries_are_sliced_independently(self):
        d=detection();points=np.vstack([reference_queries(m) for m in d["markers"]]).tolist()
        row=dict(point_tracks_top=points,point_visibility_logits=list(range(68)))
        for i,m in enumerate(d["markers"]):
            sliced=slice_prediction(row,i)
            self.assertEqual([sliced["x_top"],sliced["y_top"]],m["center_top"])
            self.assertEqual(sliced["visibility_logit"],i*17)

    def test_nonfinite_prediction_crashes(self):
        p=prediction(marker(0,(200,200)));p["point_tracks_top"][0][0]=float("nan")
        with self.assertRaises(ValueError):region_candidates([],p)


class ScheduleAndOutputTests(unittest.TestCase):
    def test_bracketing_references(self):
        roots=[dict(detection=dict(frame=f)) for f in (100,130,160,200)]
        selected=choose_references([dict(frame=140),dict(frame=150)],roots)
        self.assertEqual([r["detection"]["frame"] for r in selected],[130,160])

    def test_same_reference_not_duplicated(self):
        root=dict(detection=dict(frame=135))
        self.assertEqual(len(choose_references([dict(frame=135)],[root])),1)

    def test_empty_reference_pool_returns_empty(self):
        self.assertEqual(choose_references([dict(frame=135)],[]),[])

    def test_reference_eligibility_is_independent_per_identity(self):
        roots=[dict(detection=dict(frame=100),eligible_identities=["main_left"]),
               dict(detection=dict(frame=130),eligible_identities=["main_right","tail_left","tail_right"])]
        chosen=choose_identity_references([dict(frame=140)],roots)
        self.assertEqual([(r["detection"]["frame"],r["selected_identities"]) for r in chosen],
                         [(100,["main_left"]),(130,["main_right","tail_left","tail_right"])])

    def test_numbered_image_and_independent_checker(self):
        gray=np.full((3000,4096,3),127,np.uint8)
        rows={name:dict(identity_id=name,point_number=NUMBERS[name],identified=True,x_top=x,y_top=y)
              for name,(x,y) in zip(IDENTITIES,[(.1,.1),(4095.,2999.),(123.4,567.8),(2000.2,1000.5)])}
        image=gray.copy();draw_points(image,list(rows.values()))
        check_overlay(gray,image,rows)
        image[100,100]=0
        with self.assertRaises(AssertionError):check_overlay(gray,image,rows)

    def test_input_audit_blocks_old_versions_and_other_v5_runs(self):
        program = """from pathlib import Path
import input_isolation
from input_isolation import install_input_isolation
root=Path(input_isolation.__file__).resolve().parents[1]
state=install_input_isolation('/home/em/szy/input',root/'results/audit_scope_test/input_audit.json')
for path in ('/home/em/szy/v4.2/当前运行.json','/home/em/szy/v5/当前运行.json',str(root/'results/another_run/observations.json')):
 try:
  with open(path,'rb') as stream:stream.read(1)
 except PermissionError:pass
 else:raise AssertionError('history access was not denied')
with open('/home/em/szy/input/BC-PC01-C0/frame_000135.bmp','rb') as stream:
 assert stream.read(2)==b'BM'
assert len(state.denied)==3 and state.read_events==1
"""
        result=subprocess.run([sys.executable,"-B","-c",program],cwd=Path(__file__).resolve().parent,
                              env=dict(os.environ,PYTHONDONTWRITEBYTECODE="1"),capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stderr)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--report",type=Path,required=True);args=parser.parse_args()
    suite=unittest.defaultTestLoader.loadTestsFromModule(__import__(__name__))
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    report=dict(status="passed" if result.wasSuccessful() else "failed",version="v5",tests=result.testsRun,
                passed=result.testsRun-len(result.failures)-len(result.errors),failed=len(result.failures)+len(result.errors),
                errors=[str(t)+"\n"+msg for t,msg in result.failures+result.errors])
    dump_new(args.report,report)
    raise SystemExit(0 if result.wasSuccessful() else 1)
