import io, math, unittest, tempfile, zipfile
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
    def test_finite_loss_and_invalid_targets(self):
        x=np.array([[0,1,2,3]],np.int64);y=np.array([1])
        p=init(1,'dense');p['bo'][1]=-1000.
        loss,g=loss_grad(p,x,y,'dense')
        self.assertTrue(np.isfinite(loss));self.assertGreater(loss,1000.)
        self.assertTrue(all(np.isfinite(v).all() for v in g.values()))
        for bad in (np.array([-1]),np.array([256]),np.array([1.]),np.array([[1]]),np.array([],dtype=int)):
            with self.assertRaises(ValueError):loss_grad(p,x,bad,'dense')
        with self.assertRaises(ValueError):forward(p,x,'unknown')
        with self.assertRaises(ValueError):windows([])
        with self.assertRaises(ValueError):evaluate(p,x[:0],y[:0],'dense')
    def test_normal_loss_and_windows_parity(self):
        rng=np.random.default_rng(42);x=rng.integers(0,VOCAB,size=(64,CTX),dtype=np.int64);y=rng.integers(0,VOCAB,size=64,dtype=np.int64)
        for arm in ('dense','memory'):
            p=init(42,arm);z,_=forward(p,x,arm);z-=z.max(1,keepdims=True)
            exp=np.exp(z);prob=exp/exp.sum(1,keepdims=True)
            self.assertEqual(loss_grad(p,x,y,arm)[0],float(-np.log(prob[np.arange(len(y)),y]).mean()))
        pars=[b'hello world',bytes(range(256))]
        old=[np.lib.stride_tricks.sliding_window_view(np.frombuffer(p,np.uint8),CTX+1) for p in pars]
        xx,yy=windows(pars)
        np.testing.assert_array_equal(xx,np.concatenate([m[:,:CTX] for m in old]).astype(np.int64))
        np.testing.assert_array_equal(yy,np.concatenate([m[:,CTX] for m in old]).astype(np.int64))
    def test_ngram_bounded_cache_parity(self):
        rng=np.random.default_rng(43);x=rng.integers(0,VOCAB,size=(96,CTX),dtype=np.int64);y=rng.integers(0,VOCAB,size=len(x),dtype=np.int64)
        z=rng.integers(0,VOCAB,size=(4200,CTX),dtype=np.int64);t=rng.integers(0,VOCAB,size=len(z),dtype=np.int64)
        z=np.concatenate((z,z[:32]));t=np.concatenate((t,t[:32]))
        # Original interpolation arithmetic, unbounded reference cache, tiny bounded test.
        tables=[defaultdict(Counter) for _ in range(CTX+1)]
        for c,v in zip(x,y):
            c=tuple(int(i) for i in c)
            for k,table in enumerate(tables):table[c[-k:] if k else ()][int(v)]+=1
        nll=correct=0.;cache={}
        for c,v in zip(z,t):
            key=tuple(int(i) for i in c)
            if key not in cache:
                p=np.full(VOCAB,1/VOCAB)
                for k,table in enumerate(tables):
                    counts=table.get(key[-k:] if k else ())
                    if counts:
                        den=sum(counts.values());p=p*10/(den+10)
                        for w,n in counts.items():p[w]+=n/(den+10)
                cache[key]=p
            p=cache[key];nll-=math.log(p[v]);correct+=p.argmax()==v
        got=ngram_baseline((x,y),(z,t));self.assertEqual(got['nll'],nll/len(t));self.assertEqual(got['accuracy'],correct/len(t))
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
            q=load_checkpoint(f,'memory')
            self.assertTrue(np.array_equal(forward(p,x,'memory')[0],forward(q,x,'memory')[0]))
    def test_checkpoint_header_bounds(self):
        for arm in ('dense','memory'):
            expected=init(7,arm)
            with tempfile.TemporaryDirectory() as td:
                path=Path(td)/'weights.npz';np.savez(path,**expected)
                loaded=load_checkpoint(path,arm)
                self.assertTrue(all(np.array_equal(expected[k],loaded[k]) for k in expected))
                with self.assertRaises(ValueError):load_checkpoint(path,'memory' if arm=='dense' else 'dense')
                for shape,dtype,payload in (((10**12,),'<f4',b''),((VOCAB,D),'|O',b''),((VOCAB,D),'<f4',b'0')):
                    with zipfile.ZipFile(path,'w',compression=zipfile.ZIP_DEFLATED) as z:
                        for k,a in expected.items():
                            b=io.BytesIO()
                            if k=='embed':
                                np.lib.format.write_array_header_1_0(b,{'descr':dtype,'fortran_order':False,'shape':shape});b.write(payload)
                            else:np.save(b,a,allow_pickle=False)
                            z.writestr(k+'.npy',b.getvalue())
                    self.assertLess(path.stat().st_size,1<<20)
                    with self.assertRaises(ValueError):load_checkpoint(path,arm)
                path.write_bytes(b'0'*((1<<20)+1))
                with self.assertRaises(ValueError):load_checkpoint(path,arm)
if __name__=='__main__':unittest.main()
