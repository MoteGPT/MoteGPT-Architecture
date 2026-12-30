import unittest
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from full_qad import PackedLinear, decode
from direct_runtime import DirectKernel,load_direct,DirectSession
from packed_cache import Session
class KernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1);cls.ks=[DirectKernel(mode='scalar'),DirectKernel(mode='auto')]
    def make(self,r,w,seed=8):
        g=torch.Generator().manual_seed(seed)
        u=torch.randint(0,15,(r*w,),dtype=torch.uint8,generator=g)
        codes=u[::2]|(u[1::2]<<4)
        scales=torch.rand((r,w//16),generator=g)*.05+.001
        return PackedLinear((codes,scales,(r,w))).eval()
    def test_numeric(self):
        for ker in self.ks:
            for r in (1,7,96,257):
                for w in (16,32,96,256,3072):
                    l=self.make(r,w);ker.bind(l);x=torch.randn(1,1,w,generator=torch.Generator().manual_seed(r+w))
                    y=ker.gemv(x,l);ref=F.linear(x,l.weight);oracle=F.linear(x.double(),l.weight.double())
                    torch.testing.assert_close(y,ref,rtol=2e-5,atol=2e-5)
                    torch.testing.assert_close(y.double(),oracle,rtol=2e-5,atol=2e-5)
    def test_invalid(self):
        for ker in self.ks:
            l=self.make(7,32)
            with self.assertRaises(ValueError):ker.gemv(torch.ones(1,32),l)
            ker.bind(l)
            for x in (torch.ones(2,32),torch.ones(31),torch.ones(32,dtype=torch.float64),torch.full((32,),float('nan')),torch.full((32,),float('inf'))):
                with self.assertRaises(ValueError):ker.gemv(x,l)
            with torch.autocast('cpu',dtype=torch.bfloat16):
                with self.assertRaises(ValueError):ker.gemv(torch.ones(32),l)
            with self.assertRaises(ValueError):ker.gemv(torch.ones(32,requires_grad=True),l)
            l.codes[0]=255
            with self.assertRaises(ValueError):ker.gemv(torch.ones(32),l)
            with self.assertRaises(ValueError):ker.bind(l)
            l=self.make(7,32);l.scales[0,0]=float('inf')
            with self.assertRaises(ValueError):ker.bind(l)
            l=self.make(7,32);ker.bind(l);l.scales=l.scales.clone()
            with self.assertRaises(ValueError):ker.gemv(torch.ones(32),l)
    def test_unchanged(self):
        for ker in self.ks:
            l=self.make(8,96);ker.bind(l);c=l.codes.clone();s=l.scales.clone()
            ker.gemv(torch.randn(96),l)
            self.assertTrue(torch.equal(l.codes,c));self.assertTrue(torch.equal(l.scales,s))
    def test_overflow(self):
        for ker in self.ks:
            l=self.make(1,16);l.codes.fill_(238);l.scales.fill_(1e20);ker.bind(l)
            with self.assertRaises(ValueError):ker.gemv(torch.full((16,),1e20),l)
if __name__=='__main__':unittest.main()
