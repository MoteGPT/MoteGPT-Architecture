"""Native Tiny CPU regression: core math is real; failure injection is local."""
import copy
import unittest
from unittest.mock import patch
import torch
from . import base, engine, fixture, production_engine as rc

def ids():
    p=base.prompt("Which identifier?","Code=violet.")
    return [(p+[7,8,9,10,11,12,13,14,7376,30001], len(p))]

def step(st,fn,stop=None):
    net,h,opt,ex,_=st
    return fn(net,h,opt,ids(),"cpu",ex,stop)

def grads(st):
    return [p.grad for p in (*st[0].parameters(),*st[1].parameters()) if p.requires_grad]

def eq(a,b):
    if torch.is_tensor(a) and torch.is_tensor(b): return torch.equal(a,b)
    if type(a) is not type(b): return False
    if isinstance(a,dict): return a.keys()==b.keys() and all(eq(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)): return len(a)==len(b) and all(eq(i,j) for i,j in zip(a,b))
    return a==b

def snap(st):
    return copy.deepcopy([st[0].state_dict(),st[1].state_dict(),st[2].state_dict()])

class DenseRCTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_native_all_modes_two_steps_exact(self):
        for mode in ("head","lora","qlora"):
            with self.subTest(mode=mode):
                a=fixture.create(mode,"source");b=fixture.create(mode,"source")
                for i in range(2):
                    torch.manual_seed(707+i)
                    got=step(a,engine.optimize_step)
                    rng=torch.get_rng_state()
                    torch.manual_seed(707+i)
                    new=step(b,rc.optimize_step)
                    self.assertEqual(got,new)
                    self.assertTrue(eq(grads(a),grads(b)))
                    self.assertTrue(eq(snap(a),snap(b)))
                    self.assertTrue(eq(rng,torch.get_rng_state()))

    def test_stop_after_dropout_and_partial_grad(self):
        for mode in ("lora","qlora"):
            with self.subTest(mode=mode):
                st=fixture.create(mode,"source");before=snap(st)
                reference=fixture.create(mode,"source")
                torch.manual_seed(293);start=torch.get_rng_state()
                def stop():
                    return not eq(start,torch.get_rng_state()) and any(g is not None for g in grads(st))
                with self.assertRaises(engine.StepCancelled):step(st,rc.optimize_step,stop)
                self.assertTrue(eq(start,torch.get_rng_state()))
                self.assertTrue(all(g is None for g in grads(st)))
                self.assertTrue(eq(before,snap(st)))
                got=step(st,rc.optimize_step)
                after=torch.get_rng_state()
                torch.set_rng_state(start)
                self.assertEqual(got,step(reference,engine.optimize_step))
                self.assertTrue(eq(snap(st),snap(reference)))
                self.assertTrue(eq(after,torch.get_rng_state()))

    def test_nonfinite_grad_cleanup_and_retry(self):
        st=fixture.create("lora","source");before=snap(st)
        torch.manual_seed(23);start=torch.get_rng_state()
        hook=st[1].output.weight.register_hook(lambda grad: torch.full_like(grad,float("nan")))
        try:
            with self.assertRaisesRegex(RuntimeError,"non-finite"):step(st,rc.optimize_step)
        finally:hook.remove()
        self.assertTrue(all(g is None for g in grads(st)))
        self.assertTrue(eq(start,torch.get_rng_state()))
        self.assertTrue(eq(before,snap(st)))
        result=step(st,rc.optimize_step)
        self.assertEqual(result[1],10)

    def test_missing_head_adapter_foreign_duplicate_rejected(self):
        for invalid in ("head","adapter","foreign","duplicate","reordered"):
            with self.subTest(invalid=invalid):
                st=fixture.create("lora","source")
                spec=st[2].param_groups[0]["params"]
                if invalid=="head":spec.pop(0)
                elif invalid=="adapter":spec.pop()
                elif invalid=="foreign":spec[0]=torch.nn.Parameter(torch.zeros(1))
                elif invalid=="duplicate":spec[-1]=spec[0]
                else:spec[0],spec[1]=spec[1],spec[0]
                before=snap(st)
                with self.assertRaisesRegex(ValueError,"exactly once"):step(st,rc.optimize_step)
                self.assertTrue(eq(before,snap(st)))

    def test_optimizer_failure_is_fatal(self):
        st=fixture.create("head","source");opt=st[2]
        original=opt.step
        def fail():
            original()
            raise RuntimeError("synthetic post-update error")
        with patch.object(opt,"step",side_effect=fail) as attempt:
            with self.assertRaises(rc.UnusableTrainingState):step(st,rc.optimize_step)
            self.assertEqual(attempt.call_count,1)
        with self.assertRaises(rc.UnusableTrainingState):step(st,rc.optimize_step)
        self.assertTrue(all(g is None for g in grads(st)))
if __name__=="__main__":unittest.main(verbosity=2)
