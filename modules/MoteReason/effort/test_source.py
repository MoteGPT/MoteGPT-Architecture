import unittest,hashlib,io,tempfile,zipfile
from pathlib import Path
import numpy as np
from effort import route,run,Model,SHAPES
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
    def test_requested_stable_ties_and_invalid_inputs(self):
        rng=np.random.default_rng(42);n=4096
        z=rng.normal(size=(n,16));h=rng.choice([2,3],size=n)
        for budget in (0,1,2000,n):
            score=(h==3).astype(float);idx=np.argsort(-score,kind='stable')[:budget];idx=idx[score[idx]>0]
            expected=np.zeros(n,dtype=bool);expected[idx]=True
            np.testing.assert_array_equal(route(z,budget,'requested-depth',h),expected)
        m=OracleFixture();src=np.tile(np.arange(16),(4,1));dst=(src+1)%16
        for budget,policy in ((-1,'requested-depth'),(True,'requested-depth'),(2,'unknown')):
            with self.assertRaises(ValueError):run(m,src,dst,np.arange(4),np.array([2,3,2,3]),budget,policy)
        self.assertEqual(m.calls,[])
    def test_checkpoint_header_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'weights.npz'
            np.savez(path,**{k:np.ones(shape,np.float32) for k,shape in SHAPES.items()})
            self.assertEqual(len(Model(path,hashlib.sha256(path.read_bytes()).hexdigest()).w),len(SHAPES))
            for shape,dtype,payload in (((10**12,),'<f4',b''),((16,48),'|O',b''),((16,48),'<f4',b'0')):
                with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
                    for k,expected in SHAPES.items():
                        b=io.BytesIO()
                        if k=='embed.weight':
                            np.lib.format.write_array_header_1_0(b,{'descr':dtype,'fortran_order':False,'shape':shape});b.write(payload)
                        else:np.save(b,np.ones(expected,np.float32),allow_pickle=False)
                        z.writestr(k+'.npy',b.getvalue())
                self.assertLess(path.stat().st_size,1<<20)
                with self.assertRaises(ValueError):Model(path,hashlib.sha256(path.read_bytes()).hexdigest())
    def test_budget(self):
        z=np.zeros((4,16));h=np.array([2,3,2,3])
        np.testing.assert_equal(route(z,1,'requested-depth',h),[False,True,False,False])
        with self.assertRaises(ValueError):route(z,True)
if __name__=='__main__':unittest.main()
