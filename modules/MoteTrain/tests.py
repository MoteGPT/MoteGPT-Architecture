import unittest,torch
from nexus import nf4
from stream_nf4 import StreamNF4
from fast_tile import CStream,Decoder
from s1_geometry import make
from geometry2 import bit
class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_exact_tile(self):
        for r,w in ((1,1),(3,7),(9,64),(17,65),(65,3),(101,96),(17,3072)):
            l=make(r,w,32+r+w);l.scales[0]=0
            lut=nf4.pair_lut(l.table)
            for mode in ('scalar','auto'):
                d=Decoder(mode)
                for tile in (1,7,128):
                    for lo in range(0,r,tile):
                        hi=min(r,lo+tile);self.assertTrue(bit(d.tile(l,lo,hi),nf4.dequantize_rows(l,lo,hi,torch.float32,lut)))
    def test_forward_backward(self):
        for r,w in ((3,7),(17,65),(65,3),(101,96),(17,3072)):
            l=make(r,w,31+r+w);a=StreamNF4(l,7);b=CStream(l,7)
            x=torch.randn(2,3,w)*.05;x.requires_grad_()
            y=a(x);z=b(x);g=torch.randn_like(y)
            self.assertTrue(bit(y,z));self.assertTrue(bit(torch.autograd.grad(y,x,g)[0],torch.autograd.grad(z,x,g)[0]))
    def test_noncontiguous_bias(self):
        l=make(3,7,42);l.bias=torch.tensor([1.,2.,3.]);x=torch.randn(7,4).transpose(0,1).requires_grad_()
        a=StreamNF4(l,2);b=CStream(l,2);y=a(x);z=b(x);g=torch.randn_like(y)
        self.assertTrue(bit(y,z));self.assertTrue(bit(torch.autograd.grad(y,x,g)[0],torch.autograd.grad(z,x,g)[0]))
    def test_guards(self):
        l=make(7,8,7);d=Decoder();m=CStream(l,3,d)
        for lo,hi in ((-1,2),(4,4),(1,8),(True,2)):
            with self.assertRaises(ValueError):d.tile(l,lo,hi)
        with torch.autocast('cpu',dtype=torch.bfloat16):
            with self.assertRaises(ValueError):m(torch.randn(8))
        for x in (torch.randn(7),torch.randn(8,dtype=torch.float64),torch.full((8,),float('nan'))):
            with self.assertRaises(ValueError):m(x)
        l.scales[0]+=1
        with self.assertRaises(ValueError):m(torch.randn(8))
    def test_mutation_after_forward(self):
        l=make(7,8,9);m=CStream(l,3);x=torch.randn(8,requires_grad=True);y=m(x);m.scales[0]+=1
        with self.assertRaises(RuntimeError):y.sum().backward()
    def test_mutated_geometry(self):
        l=make(3,7,9)
        for build in (StreamNF4,CStream):
            for tile in (-1,0,513,True):
                m=build(l,3);m.tile=tile
                with self.assertRaises(ValueError):m(torch.ones(7))
            m=build(l,3);m.out_features,m.in_features=7,3
            with self.assertRaises(ValueError):m(torch.ones(3))
        l.in_features=65537
        with self.assertRaises(ValueError):Decoder().tile(l,0,1,validated=True)
if __name__=='__main__':unittest.main()
