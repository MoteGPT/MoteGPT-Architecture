import unittest
import numpy as np
from effort import route,run
class OracleFixture:
    def __init__(self):self.calls=[]
    def prepare(self,src,dst,start,marker):return start,src,dst
    def step(self,s,k,v):
        self.calls.append(len(s));return (s+1)%16
    def logits(self,s):return np.eye(16)[s]
class Tests(unittest.TestCase):
    def test_requested(self):
        m=OracleFixture(); src=np.tile(np.arange(16),(4,1));dst=(src+1)%16
        s=np.arange(4);h=np.array([2,3,2,3]);out,mask=run(m,src,dst,s,h,2,'requested-depth')
        self.assertEqual(m.calls,[4,4,2]);np.testing.assert_equal(out.argmax(1),s+h)
    def test_budget(self):
        z=np.zeros((4,16));h=np.array([2,3,2,3])
        np.testing.assert_equal(route(z,1,'requested-depth',h),[False,True,False,False])
        with self.assertRaises(ValueError):route(z,True)
if __name__=='__main__':unittest.main()
