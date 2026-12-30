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
            l=self.make(7,32);ker.bind(l);l.codes.data=l.codes.detach().clone()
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
    def make_archive(self):
        import io
        from model_t1 import MicroDecoder
        model=MicroDecoder('transformer').eval()
        data={};rng=np.random.default_rng(20261230)
        for key,w in model.named_parameters():
            if w.ndim==2:
                n=w.numel()//2
                data[key+'.codes']=rng.integers(0,15,n,dtype=np.uint8)|(rng.integers(0,15,n,dtype=np.uint8)<<4)
                data[key+'.scales']=rng.uniform(.001,.01,(w.shape[0],w.shape[1]//16)).astype(np.float32)
            else:data[key+'.fp32']=np.ones(tuple(w.shape),np.float32)
        target=io.BytesIO();np.savez(target,**data)
        return target.getvalue(),model
    def test_artifact_geometry_before_allocation(self):
        import io,zipfile
        from full_qad import packed_model,read_artifact
        blob,model=self.make_archive()
        packed,_=packed_model(blob)
        self.assertFalse(any(layer.training for layer in packed.modules()))
        for invalid_shape in ((1<<60,), (1,)):
            bad=io.BytesIO();header=io.BytesIO()
            np.lib.format.write_array_header_1_0(header,{'descr':'|u1','fortran_order':False,'shape':invalid_shape})
            with zipfile.ZipFile(io.BytesIO(blob)) as src,zipfile.ZipFile(bad,'w') as dst:
                assert 'embed.weight.codes.npy' in src.namelist()
                for name in src.namelist():
                    dst.writestr(name,header.getvalue() if name=='embed.weight.codes.npy' else src.read(name))
            with self.assertRaisesRegex(ValueError,'header geometry'):
                read_artifact(bad.getvalue(),model)
    def test_session_compact_cache_and_parity(self):
        from model_t1 import MicroDecoder
        m=MicroDecoder('transformer').eval();s=Session(m)
        ids=torch.arange(104,dtype=torch.long).view(1,-1)
        with torch.inference_mode():full=m(ids,True)
        first=s.step(ids[:,:96],True)
        stores={t.untyped_storage().data_ptr():t.untyped_storage().nbytes() for pair in s.kv for t in pair}
        self.assertEqual(sum(stores.values()),s.cache_bytes())
        second=s.step(ids[:,96:],True)
        torch.testing.assert_close(torch.cat((first,second),dim=1),full,atol=3e-5,rtol=3e-5)
        seen=s.seen
        with self.assertRaises(ValueError):s.step(torch.tensor([[256]]))
        self.assertEqual(s.seen,seen)
        s.clear();self.assertEqual(s.cache_bytes(),0)
    def test_shared_direct_session(self):
        blob,_=self.make_archive()
        with torch.inference_mode():model,_=load_direct(blob,self.ks[1])
        s=DirectSession(model,self.ks[1])
        ref=Session(model)
        ids=torch.arange(8,dtype=torch.long).view(1,-1)
        for chunk in (ids[:,:7],ids[:,7:]):
            torch.testing.assert_close(s.step(chunk,True),ref.step(chunk,True),atol=3e-5,rtol=3e-5)
        self.assertEqual(s.cache_bytes(),ref.cache_bytes())
    def test_exact_unpack_with_noncontiguous_input(self):
        c=torch.randint(0,256,(96,),dtype=torch.uint8)[::2]
        s=torch.rand(3,2)
        old=(torch.stack((c&15,c>>4),dim=-1).flatten().to(torch.int16)-7).reshape(3,2,16)*s[...,None]
        self.assertTrue(torch.equal(old.reshape(3,32).view(torch.int32),decode(c,s,(3,32)).view(torch.int32)))
if __name__=='__main__':unittest.main()
