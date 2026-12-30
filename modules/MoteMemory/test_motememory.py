import math, unittest, tempfile
import numpy as np
from motememory import *

class Tests(unittest.TestCase):
    def test_equal_params(self):
        tot=lambda p:sum(v.size for v in p.values())
        self.assertEqual(tot(init(1,'dense')),tot(init(1,'memory')))
        self.assertEqual(tot(init(1,'dense')),49472)
    def test_repro(self):
        a,b=init(4,'memory'),init(4,'memory')
        self.assertTrue(all(np.array_equal(a[k],b[k]) for k in a))
    def test_hash_causal(self):
        x=np.array([[1,2,3,4],[9,2,3,4],[1,8,7,6]],np.int64)
        self.assertEqual(idx(x,2)[0],idx(x,2)[1])
        self.assertEqual(idx(x,3)[0],idx(x,3)[1])
        self.assertTrue((idx(x,4)<128).all())
        self.assertTrue((idx(x,4)>=0).all())
    def test_invalid_input(self):
        with self.assertRaises(ValueError):forward(init(1,'memory'),np.array([[1,2,3,256]]),'memory')
        with self.assertRaises(ValueError):forward(init(1,'memory'),np.array([[1,2,3,4,5]]),'memory')
    def test_grads(self):
        x=np.array([[1,5,8,9],[1,5,8,9],[1,4,8,9],[2,4,8,9]],np.int64)
        y=np.array([9,13,66,2])
        for arm in ('dense','memory'):
            p=init(42,arm); loss,g=loss_grad(p,x,y,arm)
            self.assertTrue(np.isfinite(loss))
            for k in p:
                i=np.unravel_index(np.abs(g[k]).argmax(),g[k].shape)
                old=p[k][i].copy(); eps=.003
                p[k][i]=old+eps; a=loss_grad(p,x,y,arm)[0]
                p[k][i]=old-eps; b=loss_grad(p,x,y,arm)[0]
                p[k][i]=old
                self.assertAlmostEqual((a-b)/(2*eps),float(g[k][i]),delta=4e-4,msg=(arm,k,i))
    def test_split(self):
        with tempfile.TemporaryDirectory() as td:
            fixture=Path(td)/'source.txt'
            fixture.write_text('*** START OF THE PROJECT GUTENBERG EBOOK FIXTURE ***\n\n'+'\n\n'.join('Original synthetic paragraph number '+str(i) for i in range(30))+'\n\n*** END OF THE PROJECT GUTENBERG EBOOK FIXTURE ***')
            pp,meta=chunks(fixture)
        hashes=meta['paragraph_sha256']
        self.assertTrue(all(set(hashes[i]).isdisjoint(hashes[j]) for i in range(3) for j in range(i)))
        for pars in pp:
            xx,yy=windows(pars)
            self.assertEqual(len(xx),sum(len(p)-CTX for p in pars))
            self.assertTrue(np.array_equal(xx[0],np.frombuffer(pars[0],np.uint8)[:CTX]))
            self.assertEqual(yy[0],pars[0][CTX])
    def test_roundtrip(self):
        p=init(8,'memory'); x=np.array([[7,8,9,10],[11,12,13,14]],dtype=np.int64)
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'p.npz'; np.savez(f,**p)
            with np.load(f,allow_pickle=False) as z: q=dict(z)
            self.assertTrue(np.array_equal(forward(p,x,'memory')[0],forward(q,x,'memory')[0]))
if __name__=='__main__':unittest.main()
