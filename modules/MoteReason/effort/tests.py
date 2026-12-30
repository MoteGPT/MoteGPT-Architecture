import unittest,subprocess,sys,json
from effort import *
ROOT=Path(__file__).parent
PATH=ROOT/'weights/query_loop-841/weights.npz'
PIN='20c3df64973c19c78ab7ffc54a72806fed78c0d703373ae10e1c73cafd24bb9f'
class Tests(unittest.TestCase):
    def setUp(self):
        self.model=Model(PATH,PIN);self.src=np.tile(np.arange(16),(4,1));self.dst=(self.src+1)%16
        self.start=np.arange(4);self.h=np.array([2,3,2,3])
    def test_strict_pin(self):
        with self.assertRaises(ValueError):Model(PATH,'0'*64)
    def test_bad_arguments(self):
        a=np.zeros((4,16))
        for bad in (True,-1,5,1.5):
            with self.assertRaises(ValueError):route(a,bad)
        a[0,0]=np.nan
        with self.assertRaises(ValueError):route(a,1)
        with self.assertRaises(ValueError):run(self.model,self.src,self.dst,self.start,np.array([1,2,3,4]),1,'requested-depth')
    def test_budget_and_ties(self):
        z=np.zeros((4,16))
        np.testing.assert_array_equal(route(z,2),[1,1,0,0])
        np.testing.assert_array_equal(route(z,3,'requested-depth',self.h),[0,1,0,1])
        np.testing.assert_array_equal(route(z,0,'requested-depth',self.h),[0,0,0,0])
        np.testing.assert_array_equal(route(z,1,'requested-depth',self.h),[0,1,0,0])
    def test_actual_steps(self):
        count=[];step=self.model.step
        def wrapped(s,k,v):count.append(len(s));return step(s,k,v)
        self.model.step=wrapped
        logits,mask=run(self.model,self.src,self.dst,self.start,self.h,2,'requested-depth')
        self.assertEqual(count,[4,4,2])
        np.testing.assert_array_equal(logits.argmax(-1),(self.start+self.h)%16)
    def test_cli_complete_and_incomplete(self):
        args=[sys.executable,'-B',str(ROOT/'effort.py'),'--weights',str(PATH),'--sha256',PIN,'--dest',','.join(str((i+1)%16) for i in range(16)),'--start','4','--hops','3']
        for d in (2,3):
            r=json.loads(subprocess.check_output([*args,'--max-passes',str(d)]))
            self.assertEqual(r['actual_body_passes'],d)
            self.assertEqual(r['complete'],d==3)
            self.assertEqual(r['prediction'],7 if d==3 else None)
if __name__=='__main__':unittest.main()
