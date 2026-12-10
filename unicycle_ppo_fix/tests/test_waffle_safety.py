import unittest
from waffle_pi.safety import safe_command


class TestSafety(unittest.TestCase):
    def command(self, ranges=(2.,), **kwargs):
        args=dict(fresh=True,armed=True,estop=False)
        args.update(kwargs)
        return safe_command(.26,1.82,ranges,.12,3.5,**args)

    def test_caps(self):
        v,w=self.command()
        self.assertLessEqual(v,.100001)
        self.assertLessEqual(w,.500001)
        self.assertGreater(v,0.)

    def test_recorded_caps(self):
        caps=dict(fresh=True,armed=True,estop=False,max_v=.15,max_w=1.)
        self.assertAlmostEqual(safe_command(.26,0.,(2.,),.12,3.5,**caps)[0],.15,places=6)
        self.assertAlmostEqual(safe_command(0.,1.82,(2.,),.12,3.5,**caps)[1],1.,places=6)
        # Combined requests are further scaled so that no wheel exceeds its rim-speed limit.
        v,w=safe_command(.26,1.82,(2.,),.12,3.5,**caps)
        self.assertLess(v,.15)
        self.assertAlmostEqual(w/v,1./.15,places=4)
        for caps in ({'max_v':.23},{'max_w':1.9},{'max_v':0.},{'max_w':-1.},{'max_v':float('nan')}):
            self.assertEqual(self.command(**caps),(0.,0.))

    def test_faster_cap_needs_more_clearance(self):
        # 0.53 m clears the 0.10 m/s stopping envelope (0.51 m) but not the 0.15 m/s one (0.55 m).
        self.assertGreater(self.command((.53,))[0],0.)
        self.assertEqual(self.command((.53,),max_v=.15,max_w=1.),(0.,0.))

    def test_fail_closed(self):
        for kwargs in ({'fresh':False},{'armed':False},{'estop':True}):
            self.assertEqual(self.command(**kwargs),(0.,0.))
        for ranges in ((.2,),(.01,),(float('nan'),),(float('inf'),),()):
            self.assertEqual(self.command(ranges),(0.,0.))

    def test_measured_speed_and_coverage(self):
        from waffle_pi.safety import scan_coverage
        import math
        self.assertTrue(scan_coverage([2.]*360,math.pi/180,.12,3.5))
        self.assertFalse(scan_coverage([2.]*180,math.pi/180,.12,3.5))
        self.assertFalse(scan_coverage([float('inf')]*45+[2.]*315,math.pi/180,.12,3.5))
        self.assertEqual(self.command((.53,),measured_speed=.26),(0.,0.))
