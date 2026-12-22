import unittest
import numpy as np
from live_watch import Measurements
from rally3d.geometry.flight import _xyz
from rally3d.geometry.camera import fit_camera
from rally3d.watch import measure_flight
from test_stream import corners


class SpeedTest(unittest.TestCase):
    def test_do_not_measure_gaps_or_display(self):
        a = dict(frame=1, t=0, x=0, y=0, z=.2, segment=1, shot=0)
        b = dict(a, frame=2, y=.3, t=.06)
        self.assertAlmostEqual(measure_flight([a,b])["speed_kmh"],18.)
        for change in [dict(frame=3),dict(t=.2),dict(segment=2),dict(shot=2),
                       dict(x=None, display={"x":.3})]:
            self.assertIsNone(measure_flight([a,b|change])["speed_kmh"])

    def test_identical_event_dedup_speed_and_flush(self):
        camera=fit_camera(640,360,np.array(corners())*[640,360])
        watch=Measurements(camera)
        self.addCleanup(watch.close)
        times=np.arange(13)*.04
        anchor=np.array([.05,.43,.02])
        xyz=_xyz(anchor,times,.24,np.array([.3,6.,.28,5.64,-2.,0]),1.05,.85)
        u,v=camera.project(anchor)
        contact=dict(t=.24,frame=6,x=anchor[0],y=anchor[1],source="trajectory",u=u,v=v)
        records={}
        for i,(xy,t) in enumerate(zip(camera.project(xyz),times)):
            row=dict(frame=i,t=t,u=xy[0],v=xy[1],confidence=1.)
            for e in watch.add(row,[contact] if i>=9 else []):
                records[e["id"]]=e
        self.assertEqual(len(records),1)
        self.assertTrue(records[1]["pending"])
        update,=watch.finish()["events"]
        self.assertEqual(update["id"],1)
        self.assertFalse(update["pending"])
        expected=3.6*np.linalg.norm(np.diff(xyz,axis=0),axis=1).sum()/.48
        self.assertAlmostEqual(update["flight"]["speed_kmh"],expected,delta=.5)
        self.assertEqual(watch.finish()["events"],[])

    def test_cut_and_no_fit(self):
        camera=fit_camera(640,360,np.array(corners())*[640,360])
        watch=Measurements(camera)
        self.addCleanup(watch.close)
        row=dict(frame=3,t=123456.,u=None,v=None,confidence=0)
        hit=dict(t=row["t"],frame=3,x=0,y=0,u=300,v=217,source="trajectory")
        first,=watch.add(row,[hit])
        self.assertEqual(first["t"],0)
        watch.cut()
        changes=watch.add(dict(row,t=123457.,frame=4),[dict(t=123457.,frame=4,x=0,y=0,u=300,v=217,source="trajectory")])
        changes+=watch.finish()["events"]
        final={e["id"]:e for e in changes}
        self.assertEqual([final[i]["shot"] for i in [1,2]],[0,1])
        self.assertTrue(all(not e["pending"] and e["flight"] is None for e in final.values()))
