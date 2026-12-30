import hashlib,io,tempfile,unittest,zipfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from pointer import PointerLoop, graph_data, SYMBOLS, B, STEPS, save_model, restore
from predict import load_pinned

class PointerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
    def setUp(self):
        self.m=PointerLoop(74).eval()
        self.src=torch.arange(SYMBOLS).repeat(4,1)
        self.dst=(self.src+torch.arange(1,5)[:,None])%SYMBOLS
        self.start=torch.tensor([0,5,11,15])
        self.hops=torch.tensor([1,3,1,3])
    def test_exact_depth_hooks(self):
        counts=[]
        h=self.m.loop.register_forward_pre_hook(lambda module,args:counts.append(len(args[0])))
        try:
            with torch.no_grad():out,d=self.m(self.src,self.dst,self.start,self.hops,"query")
        finally:h.remove()
        self.assertEqual(counts,[4,2,2])
        torch.testing.assert_close(d,self.hops,rtol=0,atol=0)
        with torch.no_grad():
            for i,h in enumerate(self.hops):
                ref,_=self.m(self.src[i:i+1],self.dst[i:i+1],self.start[i:i+1],self.hops[i:i+1],f"fixed{int(h)}")
                torch.testing.assert_close(out[i],ref[0],rtol=1e-5,atol=2e-6)
    def test_shared_body_grad(self):
        m=self.m;control=PointerLoop(74).eval();y=torch.tensor([6,8,2,1])
        out,_=m(self.src,self.dst,self.start,self.hops,"query");F.cross_entropy(out,y).backward()
        vals=[]
        for i,h in enumerate(self.hops):
            l,_=control(self.src[i:i+1],self.dst[i:i+1],self.start[i:i+1],self.hops[i:i+1],f"fixed{int(h)}")
            vals.append(l)
        F.cross_entropy(torch.cat(vals),y).backward()
        for (na,a),(nb,b) in zip(m.named_parameters(),control.named_parameters()):
            self.assertEqual(na,nb);torch.testing.assert_close(a.grad,b.grad,rtol=1e-4,atol=2e-6)
    def test_table_permutation_invariance(self):
        p=torch.arange(SYMBOLS-1,-1,-1)
        with torch.no_grad():
            l1,_=self.m(self.src,self.dst,self.start,self.hops,"query")
            l2,_=self.m(self.src[:,p],self.dst[:,p],self.start,self.hops,"query")
        torch.testing.assert_close(l1,l2,rtol=1e-5,atol=2e-6)
    def test_depth_budget_and_random(self):
        m=self.m;mask=torch.tensor([True,False,True,False])
        with torch.no_grad():
            for mode in ("query","random","fixed2"):
                _,d=m(self.src,self.dst,self.start,self.hops,mode,mask)
                self.assertEqual(int(d.sum()),8)
        self.assertEqual(len([k for k in m.state_dict() if k.startswith("loop.q.")]),1)
    def test_save_reload(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"weights.npz";save_model(self.m,p);r=restore(p)
            with torch.no_grad():
                l1,_=self.m(self.src,self.dst,self.start,self.hops)
                l2,_=r(self.src,self.dst,self.start,self.hops)
                torch.testing.assert_close(l1,l2,rtol=0,atol=0)
    def test_checkpoint_bounded_and_pinned(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'weights.npz';save_model(self.m,p)
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertIsInstance(restore(p,expected_sha=digest),PointerLoop)
            with self.assertRaises(ValueError):restore(p,expected_sha='0'*64)
            p.write_bytes(b'0'*((1<<20)+1))
            with self.assertRaises(ValueError):restore(p)
            # Compressed archive with the correct names but oversized decoded contents.
            with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
                for k in self.m.state_dict():z.writestr(k+'.npy',b'0'*(1<<20))
            self.assertLess(p.stat().st_size,1<<20)
            with self.assertRaises(ValueError):restore(p)
            # Even small, correctly named members can claim giant shapes.
            # Both restoration and the public pinned predictor must fail before decoding.
            for shape,dtype,payload in (((10**12,),'<f4',b''),((16,48),'|O',b''),((16,48),'<f4',b'0')):
                with zipfile.ZipFile(p,'w',compression=zipfile.ZIP_DEFLATED) as z:
                    for k,v in self.m.state_dict().items():
                        b=io.BytesIO()
                        if k=='embed.weight':
                            np.lib.format.write_array_header_1_0(b,{'descr':dtype,'fortran_order':False,'shape':shape});b.write(payload)
                        else:np.save(b,v.detach().numpy(),allow_pickle=False)
                        z.writestr(k+'.npy',b.getvalue())
                self.assertLess(p.stat().st_size,1<<20)
                with self.assertRaises(ValueError):restore(p)
                with self.assertRaises(ValueError):load_pinned(Path(d),hashlib.sha256(p.read_bytes()).hexdigest())
    def test_graph_split_and_labels(self):
        parts=graph_data();seen=set()
        self.assertEqual(len(parts[0]["src"]),B*STEPS)
        for part in parts:
            self.assertTrue(np.all(part["hops"].reshape(-1,B).sum(1)==2*B))
            for src,dst,start,hops,y in zip(part["src"],part["dst"],part["start"],part["hops"],part["labels"]):
                f=np.empty(SYMBOLS,dtype=np.uint8);f[src]=dst
                key=f.tobytes();self.assertNotIn(key,seen);seen.add(key)
                t=int(start)
                for _ in range(int(hops)):t=int(f[t])
                self.assertEqual(t,int(y))
    def test_invalid_input(self):
        m=self.m
        with self.assertRaises(ValueError):m(self.src,self.dst,self.start,torch.zeros_like(self.hops))
        with self.assertRaises(ValueError):m(self.src.float(),self.dst,self.start,self.hops)
        with self.assertRaises(ValueError):m(self.src+100,self.dst,self.start,self.hops)
        with self.assertRaises(ValueError):m(self.src,self.dst,self.start,self.hops,"random")

if __name__=="__main__":unittest.main()
