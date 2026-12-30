import copy,unittest
import numpy as np
import torch
from torch.nn import functional as F
from .model import MicroDecoder
from .data import dataset

class Micro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_split_and_counts(self):
        x,y,t,s=dataset(21,256)
        xx,yy,tt,u=dataset(87,128,s,split="test")
        self.assertFalse(s[0]&u[0]);self.assertFalse(s[1]&u[1])
        self.assertEqual(len(s[0]),256);self.assertEqual(len(u[0]),128)
        self.assertEqual(np.bincount(t).tolist(),[64]*4)
        self.assertEqual(np.bincount(tt).tolist(),[32]*4)
        for X,Y,T in ((x,y,t),(xx,yy,tt)):
            for a,b,k in zip(X,Y,T):
                if k==2:self.assertEqual(int(b),32+(int(a[-4])-32+int(a[-2])-32)%16)
                elif k in (0,1):
                    idx=np.nonzero(a==8)[0];r={int(a[i-2]):int(a[i-1]) for i in idx}
                    self.assertEqual(int(b),r[int(a[-2])] if k==0 else r[r[int(a[-2])]])
                else:
                    idx=int(np.nonzero(a==12)[0][0]);self.assertEqual(int(b),int(a[idx+1 if a[-2]==13 else idx+9]))
    def test_model_causal_and_project(self):
        torch.manual_seed(19)
        for v in ("transformer","mote-hybrid"):
            m=MicroDecoder(v).eval()
            x=torch.randint(0,128,(2,64));bad=x.clone();bad[:,33:]=torch.randint(0,128,(2,31))
            torch.testing.assert_close(m(x,True)[:,:33],m(bad,True)[:,:33],rtol=0,atol=0)
            n=copy.deepcopy(m);target=torch.tensor([10,11])
            F.cross_entropy(m(x),target).backward()
            F.cross_entropy(n(x,True)[:,-1],target).backward()
            for a,b in zip(m.parameters(),n.parameters()):torch.testing.assert_close(a.grad,b.grad,rtol=1e-5,atol=1e-7)
            self.assertLess(sum(p.numel() for p in m.parameters()),1000000)
if __name__=="__main__":unittest.main()
