import unittest,torch
from nexus import nf4
from nf4_runtime import DirectNF4
def make(r,w,seed):
    # Synthetic fixture identical to the original benchmark helper.
    g=torch.Generator().manual_seed(seed)
    n=nf4.sizes(r,w)
    codes=torch.randint(0,256,(n*32,),generator=g,dtype=torch.uint8)
    scales=torch.rand(n,generator=g)*.01+.001
    return nf4.NF4Linear(r,w,codes,scales).eval()
class NF4Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_numeric(self):
        for r,w in ((1,1),(3,7),(8,8),(3,65),(65,3),(7,64),(9,128),(17,3072)):
            for mode in ('auto','scalar'):
                l=make(r,w,921+r+w);d=DirectNF4(l,mode=mode)
                for n in (1,3):
                    x=torch.randn(n,w)
                    with torch.inference_mode(),nf4.use_runtime(d):out=l(x)
                    with torch.inference_mode():ref=l(x)
                    torch.testing.assert_close(out,ref,rtol=3e-5,atol=3e-5)
                self.assertEqual(d.direct_calls,1);self.assertEqual(d.fallback_calls,1)
    def test_zero_and_bias(self):
        l=nf4.NF4Linear(3,7,*nf4.quantize(torch.zeros(3,7)),bias=torch.tensor([1.,2.,3.])).eval();d=DirectNF4(l)
        with torch.inference_mode(),nf4.use_runtime(d):a=l(torch.ones(1,7))
        self.assertTrue(torch.equal(a,torch.tensor([[1.,2.,3.]])))
    def test_guards(self):
        l=make(3,7,90);d=DirectNF4(l);x=torch.ones(1,7)
        with self.assertRaises(ValueError):d.linear(l,x)
        with torch.inference_mode():
            for z in (x.double(),torch.ones(1,8),torch.full((1,7),float('nan')),torch.full((1,7),float('inf'))):
                with self.assertRaises(ValueError):d.linear(l,z)
            with self.assertRaises(ValueError):d.linear(make(3,7,7),x)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                with self.assertRaises(ValueError):d.linear(l,x)
        l.scales[0]+=1
        with torch.inference_mode():
            with self.assertRaises(ValueError):d.linear(l,x)
        l=make(3,7,90);l.table[0]=0
        with self.assertRaises(ValueError):DirectNF4(l)
        l=make(3,7,90);l.scales[0]=-1
        with self.assertRaises(ValueError):DirectNF4(l)
    def test_runtime_does_not_own_model(self):
        import gc,weakref
        l=make(7,64,90);d=DirectNF4(l);ref=weakref.ref(l)
        with torch.inference_mode():d.linear(l,torch.ones(64))
        del l;gc.collect()
        self.assertIsNone(ref())
        self.assertEqual(len(d.stamps),0)
        self.assertEqual(len(d.fallback.layers),0)
        d.clear()
if __name__=='__main__':unittest.main()
