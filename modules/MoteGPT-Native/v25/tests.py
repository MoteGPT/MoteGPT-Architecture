"""Local V2.5 regression. No training, network, or writes."""
import unittest
import torch

from v2.incremental import RequestKV as V2KV
from v25.architecture import Engine25,Profile,Slot,load_reviewed,prompt


class Ring(unittest.TestCase):
    def test_wrap_and_eviction(self):
        x=torch.arange(14,dtype=torch.float32).reshape(1,1,14,1)
        slot=Slot(x,x,6,True)
        slot.write(0,x[:,:,:8],x[:,:,:8]+7)
        self.assertEqual(slot.range(2,8)[0].flatten().tolist(),[2,3,4,5,6,7])
        slot.write(8,x[:,:,8:11],x[:,:,8:11]+7)
        k,v=slot.range(5,11)
        self.assertEqual(k.flatten().tolist(),[5,6,7,8,9,10])
        self.assertTrue(torch.equal(v,k+7))
        with self.assertRaises(ValueError):slot.range(4,8)


@unittest.skipUnless(torch.cuda.is_available(),"GPU compatibility test requires CUDA")
class RTX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m=load_reviewed("cuda")
        cls.engine=Engine25(cls.m,Profile())
        cls.portable=Engine25(cls.m)

    def test_greedy_geometry_and_storage(self):
        seed=prompt("The boat is blue and the water is still.")
        payload=seed[2:-2]
        geometries=((32,1),(255,2),(256,2),(257,2),(511,2),(512,2),(513,2),(768,4),(1024,2),(1984,2))
        with torch.inference_mode(),self.engine.autocast():
            for n,p in geometries:
                with self.subTest(n=n,passes=p):
                    padded=[30000,7375]+(payload*((n+len(payload))//len(payload)))[:n-4]+[7376,7374]
                    r25,x=self.engine.begin(padded,8,p); r2=V2KV(self.m,p,n+8)
                    for _ in range(3):
                        h2=r2.step(x)[:,-1];h25=r25.step(x)[:,-1]
                        y2=self.m.head(h2).argmax(-1)[:,None];y25=self.m.head(h25).argmax(-1)[:,None]
                        self.assertTrue(torch.equal(y2,y25))
                        x=y2
                    old_bytes=sum(t.numel()*t.element_size() for ts in r2.slots.values() for t in ts)
                    self.assertLessEqual(r25.permanent_cache_bytes,old_bytes)
                    if n==1984:self.assertLess(r25.permanent_cache_bytes,old_bytes/2)

    def test_requests_independent_and_reference(self):
        a=prompt("What color is the cup?","The cup is green.")
        b=prompt("Where is the orange ball?","The orange ball is under the bench.")
        one=self.engine.generate_ids(a,limit=8)
        self.engine.generate_ids(b,limit=8)
        self.assertEqual(one,self.engine.generate_ids(a,limit=8))
        self.assertEqual(one,self.portable.generate_ids(a,limit=8))
        self.assertEqual(one,self.engine.generate_ids(a,limit=8))

if __name__=="__main__":unittest.main(verbosity=2)
