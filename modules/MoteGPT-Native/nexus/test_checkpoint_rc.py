"""Public CPU proof. Generated fixtures only; no project assets or network."""
import copy,json,tempfile,unittest
from pathlib import Path
import torch
from . import checkpoint_rc as rc,train as old,fixture
from .atomic import torch_state,json_state
from .production_engine import optimize_step

def step(st):
    # Real native graph, selected adapter/QLoRA NF4 execution, optimizer.step.
    net,head,opt,exe,cfg=st
    ids=fixture.base.prompt('Code?','Code=violet.')
    return optimize_step(net,head,opt,[(ids+[5,7376,30001],len(ids))],'cpu',exe)[1]

def make(mode):
    st=fixture.create(mode,'source')
    st[-1]['checkpoint_contract']=rc.CONTRACT
    return st

def deep_eq(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if type(a)!=type(b):return False
    if isinstance(a,dict):return a.keys()==b.keys() and all(deep_eq(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(deep_eq(x,y) for x,y in zip(a,b))
    return a==b

def snap(st):
    n,h,o,_,_=st
    return copy.deepcopy((h.state_dict(),fixture.peft.state_dict(n),o.state_dict()))

class NativeRC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_roundtrip(self):
        for mode in ('head','lora','qlora'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as dn:
                dn=Path(dn); st=make(mode);n,h,o,e,c=st
                targets=step(st)
                rc.save_state(dn,h,o,c,1,targets,base_model=n)
                n2,h2,o2,e2,c2=st2=make(mode)
                self.assertEqual(rc.load_state(dn,h2,optimizer=o2,configuration=c2,base_model=n2,allow_fixture=True),(1,targets))
                self.assertTrue(deep_eq(snap(st),snap(st2)))
                torch.manual_seed(19);step(st);torch.manual_seed(19);step(st2)
                self.assertTrue(deep_eq(snap(st),snap(st2)))
    def test_erased_active_slot_refuses_save_and_next_update(self):
        with tempfile.TemporaryDirectory() as dn:
            dn=Path(dn);st=make("head");n,h,o,e,c=st
            targets=step(st)
            param=dict(h.named_parameters())["output.weight"]
            self.assertIn(param,o.state)
            del o.state[param]
            with self.assertRaisesRegex(ValueError,"active slot"):
                rc.save_state(dn,h,o,c,1,targets,base_model=n)
            self.assertFalse(list(dn.iterdir()))
            with self.assertRaisesRegex(ValueError,"active-slot"):
                step(st)
    def test_erased_active_slot_refuses_load(self):
        with tempfile.TemporaryDirectory() as dn:
            dn=Path(dn);st=make("head");n,h,o,_,c=st;t=step(st)
            rc.save_state(dn,h,o,c,1,t,base_model=n)
            info,ck=rc.read_checkpoint(dn,True)
            del ck["optimizer"]["state"][ck["optimizer"]["rc_active_slots"][0]]
            info["sha256"]=torch_state(dn/("adapter-%d.pt"%info["slot"]),ck)
            json_state(dn/"latest.json",info)
            n2,h2,o2,_,c2=st2=make("head");before=snap(st2)
            with self.assertRaisesRegex(ValueError,"active slot"):
                rc.load_state(dn,h2,optimizer=o2,configuration=c2,base_model=n2,allow_fixture=True)
            self.assertTrue(deep_eq(before,snap(st2)))

    def test_manifest_alias(self):
        with tempfile.TemporaryDirectory() as dn:
            dn=Path(dn);st=make('head');n,h,o,_,c=st;t=step(st)
            rc.save_state(dn,h,o,c,1,t,base_model=n)
            path=dn/'latest.json'; info=json.loads(path.read_text())
            info['step']=True;json_state(path,info)
            # Original loader accepts type-confused manifest (payload integer).
            self.assertIs(old.read_checkpoint(dn,True)[0]['step'],True)
            with self.assertRaises(ValueError):rc.read_checkpoint(dn,True)
    def test_corrupt_moments_and_types_pre_mutation(self):
        with tempfile.TemporaryDirectory() as dn:
            dn=Path(dn);st=make('lora');n,h,o,_,c=st;t=step(st)
            rc.save_state(dn,h,o,c,1,t,base_model=n)
            orig_info,orig_ck=rc.read_checkpoint(dn,True)
            def install(fn):
                ck=copy.deepcopy(orig_ck);info=copy.deepcopy(orig_info);fn(ck)
                info['sha256']=torch_state(dn/('adapter-%d.pt'%info['slot']),ck)
                json_state(dn/'latest.json',info)
            def slot(z):return next(iter(z['optimizer']['state'].values()))
            def badshape(z):slot(z)['exp_avg']=torch.zeros(3)
            def nstep(z):slot(z)['step']=torch.tensor(0.5)
            def badlr(z):z['optimizer']['param_groups'][0]['lr']=True
            def nan(z):slot(z)['exp_avg'].fill_(float('nan'))
            def negative(z):slot(z)['exp_avg_sq'].fill_(-1.)
            def missing(z):del slot(z)['exp_avg_sq']
            def lowprecision(z):
                k=next(iter(z['adapter']));z['adapter'][k]=z['adapter'][k].half()
            def wronggroup(z):z['optimizer']['param_groups'][0]['params'].pop()
            for fn in (badshape,nstep,badlr,nan,negative,missing,lowprecision,wronggroup):
                with self.subTest(fn=fn.__name__):
                    install(fn);n2,h2,o2,_,c2=st2=make('lora');prev=snap(st2)
                    with self.assertRaises(ValueError):
                        rc.load_state(dn,h2,optimizer=o2,configuration=c2,base_model=n2,allow_fixture=True)
                    self.assertTrue(deep_eq(prev,snap(st2)))
            # Archive fails late after loading A/B + head for wrong Adam group.
            install(wronggroup);n2,h2,o2,_,c2=st2=make('lora');prev=snap(st2)
            with self.assertRaises(ValueError):
                old.load_state(dn,h2,optimizer=o2,configuration=c2,base_model=n2,allow_fixture=True)
            self.assertFalse(deep_eq(prev,snap(st2)))
            install(lambda x:None);n2,h2,o2,_,c2=st2=make('lora');prev=snap(st2)
            with self.assertRaises(ValueError):
                rc.load_state(dn,h2,optimizer=o2,configuration=c2|{'refine_steps':2.0},base_model=n2,allow_fixture=True)
            self.assertTrue(deep_eq(prev,snap(st2)))

if __name__=='__main__':unittest.main(verbosity=2)
