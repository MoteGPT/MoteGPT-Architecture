"""T2 synthetic CPU regressions. All persistent artifacts are isolated QA temps."""
from copy import deepcopy
from dataclasses import asdict,replace
from datetime import datetime,timezone,timedelta
from pathlib import Path
import hashlib,json,random,subprocess,sys,tempfile,unittest
from unittest.mock import patch
import torch
from torch import nn
from nexus import base,fixture,peft,chat
from nexus.head import Config,NexusHead
from nexus.engine import StepCancelled
from nexus.atomic import torch_state,json_state
from checkpoint_contract import checked_load
from .tempo_trace import TempoTrace,TempoConfig,side_nll
from .tempo_checkpoints import Binding
from .tempo_side_train import optimize_row,backward_row
from .tempo_train_state import (Plan,digest,make_optimizer,commit,load_run,
    open_run,pack_optimizer,validate_optimizer,pack_rng,validate_rng)
from .tempo_train import HOME,RUN_HOME,verify_source,_load_fixture

torch.set_num_threads(1)

def frozen(mode="head"):
    net,head,_,_,_=fixture.create(mode,"source")
    peft.training(net,False);net.eval().requires_grad_(False);head.eval().requires_grad_(False)
    return net,head

def example(q="Which?",context="Code violet.",answer="Violet."):
    p=base.prompt(q,context)
    return p+base.TOKEN.encode(answer).ids+[7376,30001],len(p)

def geometry():
    return TempoConfig(24,7,(1,4,19,256),8)

def snapshot(net,head):
    return {f"{i}:{k}":v.detach().clone() for i,m in enumerate((net,head)) for k,v in m.state_dict().items()}

def eq_nested(a,b):
    if type(a) is not type(b):return False
    if isinstance(a,torch.Tensor):return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
    if isinstance(a,dict):return set(a)==set(b) and all(eq_nested(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return len(a)==len(b) and all(eq_nested(x,y) for x,y in zip(a,b))
    return a==b

class VJPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(127)
        self.s=TempoTrace(geometry())
        with torch.no_grad():
            for p in self.s.parameters():p.normal_(0,.12)
        self.proj=nn.Linear(24,30003,bias=False).eval().requires_grad_(False)
    def test_exact_vjp_reference_across_masks_blocks(self):
        # Nonzero write/read matrices, all target positions cross mixed scan
        # and VJP chunk boundaries. Test no-source identity too.
        for policy,reader,context in (("all","mixed-v1","Code violet."),
            ("source","mixed-v1","Code violet."),("source","source-first-v1","Code violet."),
            ("source","source-first-v1","")):
            head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003),
                           copy_policy=policy,reader_policy=reader).eval().requires_grad_(False)
            ids,start=example(context=context,answer="Violet, amber and green, yes.")
            ids=torch.tensor(ids);h=torch.randn(len(ids)-1,24);labels=ids[start:];p=torch.arange(start-1,len(ids)-1)
            ref=deepcopy(self.s)
            expected=side_nll(ref,head,h,ids[:-1],p,labels,self.proj)
            expected.backward()
            for chunk in (1,3,7,128):
                for ambient in (False,True):
                    candidate=deepcopy(self.s)
                    with torch.autocast("cpu",dtype=torch.bfloat16,enabled=ambient):
                        loss,n=backward_row(candidate,head,h,ids[:-1],start,labels,self.proj,chunk)
                    self.assertEqual(n,len(labels))
                    self.assertAlmostEqual(loss,float(expected.detach()),places=5)
                    for x,y in zip(candidate.parameters(),ref.parameters()):
                        self.assertIsNotNone(x.grad)
                        torch.testing.assert_close(x.grad,y.grad,rtol=4e-5,atol=2e-6)
                    if policy=="source" and not context:
                        self.assertTrue(all(x.grad.eq(0).all() for x in candidate.parameters()))
    def test_long_reverse_vjp_no_future_and_nonzero(self):
        head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003),copy_policy="all").eval().requires_grad_(False)
        # 8192 hidden rows, 17 assistant labels, synthetic only. Gradients
        # must include events from earlier blocks, not truncate at a chunk.
        ids=torch.randint(1,29990,(8193,));h=torch.randn(8192,24);start=8176
        labels=ids[start:];pos=torch.arange(start-1,len(ids)-1)
        cfg=TempoConfig(24,7,(4,32,256,2048),64)
        a=TempoTrace(cfg);b=TempoTrace(cfg)
        b.load_state_dict(a.state_dict())
        with torch.no_grad():
            a.output.weight.normal_(0,.1);b.output.weight.copy_(a.output.weight)
        full=side_nll(a,head,h,ids[:-1],pos,labels,self.proj)
        full.backward()
        loss,n=backward_row(b,head,h,ids[:-1],start,labels,self.proj,3)
        self.assertAlmostEqual(loss,float(full.detach()),places=5);self.assertEqual(n,17)
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x.grad,y.grad,atol=2e-6,rtol=8e-5)
        self.assertGreater(float(b.rate.weight.grad.abs().sum()),0)
    def test_stop_mid_reverse_or_forward_discards_grad_and_optimizer(self):
        net,head=frozen();s=TempoTrace(geometry());o=make_optimizer(s,.001)
        original=deepcopy(s.state_dict())
        remaining=9
        def stop():
            nonlocal remaining
            remaining-=1
            return remaining<=0
        with self.assertRaises(StepCancelled):optimize_row(net,head,s,o,example(answer="A long enough answer."),1,stop)
        self.assertTrue(eq_nested(original,s.state_dict()))
        self.assertFalse(o.state)
        self.assertTrue(all(p.grad is None for p in s.parameters()))
    def test_frozen_bytes_all_three_peft_modes_and_restored_chat(self):
        for mode in ("head","lora","qlora"):
            net,head=frozen(mode);s=TempoTrace(geometry());o=make_optimizer(s,.001)
            old=snapshot(net,head)
            for i in range(3):optimize_row(net,head,s,o,example(),2)
            self.assertTrue(eq_nested(old,snapshot(net,head)))
            self.assertTrue(all(p.grad is None and not p.requires_grad for p in (*net.parameters(),*head.parameters())))
            self.assertTrue(all(torch.isfinite(p).all() for p in s.parameters()))
            self.assertGreater(float(s.output.weight.abs().sum()),0)
            seq=base.prompt("Which color?","The mug is amber.")
            list(chat.generate(net,head,seq,3,force_chunked=True,window=8,overlap=2,tempo_side=s.eval()))
    def test_reject_parameter_or_moment_storage_alias(self):
        net,head=frozen()
        s=TempoTrace(geometry())
        # Construct a distinct Parameter leaf view of an exactly sized source
        # slice; no update allowed even though Python identities differ.
        original=snapshot(net,head)
        s.value.weight=nn.Parameter(net.base.embed.weight[:s.cfg.rank])
        o=make_optimizer(s,.001)
        with self.assertRaises(ValueError):optimize_row(net,head,s,o,example(),2)
        self.assertTrue(eq_nested(original,snapshot(net,head)))
        s=TempoTrace(geometry());o=make_optimizer(s,.001)
        optimize_row(net,head,s,o,example(),2)
        old=snapshot(net,head)
        p=s.value.weight
        o.state[p]["exp_avg"]=net.base.embed.weight[:s.cfg.rank]
        with self.assertRaises(ValueError):optimize_row(net,head,s,o,example(),2)
        self.assertTrue(eq_nested(old,snapshot(net,head)))
        o=make_optimizer(s,.001);optimize_row(net,head,s,o,example(),2)
        o.state[p]["exp_avg_sq"]=o.state[p]["exp_avg"]
        with self.assertRaises(ValueError):optimize_row(net,head,s,o,example(),2)

class StateTests(unittest.TestCase):
    def setUp(self):
        self.net,self.head=frozen()
        self.s=TempoTrace(geometry());self.o=make_optimizer(self.s,.001)
        self.rows=[example("Which?", "Violet code.","Violet."),example("How many?","12 boxes.","12."),example(context="")]
        self.plan=Plan(self.rows,source_sha=digest(self.rows),seed=7,context=128,copy_policy="source")
        self.bind=Binding("1"*64,"2"*64,base.BASE_ID["tokenizer"],"source","mixed-v1",fixture=True)
        self.config=dict(lr=.001,fixture=True,source="QA",sampler=self.plan.manifest)
        self.device=torch.device("cpu")
        self.temp=tempfile.TemporaryDirectory(prefix="qa_t2_state_")
        self.path=Path(self.temp.name).resolve()
    def tearDown(self):
        self.temp.cleanup()
    def advance(self):
        optimize_row(self.net,self.head,self.s,self.o,self.plan.rows[0],4)
        return commit(self.path,self.s,self.bind,self.o,self.config,self.plan,1,1)
    def restore(self,receipt,**kw):
        args=dict(binding=self.bind,geometry=geometry(),config=self.config,plan=self.plan,device=self.device)
        args.update(kw)
        return load_run(self.path,receipt["sha256"],**args)
    def test_exact_resume_rng_optimizer_and_exposure(self):
        info=self.advance()
        expect_cpu=torch.rand(3);expect_python=random.random()
        s,o,r=self.restore(info)
        self.assertTrue(torch.equal(expect_cpu,torch.rand(3)));self.assertEqual(expect_python,random.random())
        self.assertEqual(r["sampler"],self.plan.state(1))
        self.assertEqual(len(self.plan.rows),2)
        self.assertTrue(eq_nested(pack_optimizer(self.s,self.o,1),pack_optimizer(s,o,1)))
        optimize_row(self.net,self.head,self.s,self.o,self.plan.rows[1],4)
        optimize_row(self.net,self.head,s,o,self.plan.rows[1],4)
        self.assertTrue(eq_nested(self.s.state_dict(),s.state_dict()))
        self.assertTrue(eq_nested(pack_optimizer(self.s,self.o,2),pack_optimizer(s,o,2)))
        self.assertGreater(float(s.output.weight.abs().sum()),0)
        self.assertEqual(len(list(chat.generate(self.net,self.head,base.prompt("Which?","Violet code."),1,tempo_side=s.eval()))) in (0,1),True)
    def test_plan_immutable_and_QA_rejected_by_production_chat(self):
        from .tempo_chat import read_receipt
        from dataclasses import FrozenInstanceError
        m=self.plan.manifest;m["rows"]=100
        self.assertEqual(self.plan.manifest["rows"],2)
        with self.assertRaises(FrozenInstanceError):self.plan.rows=()
        info=self.advance()
        with self.assertRaises(ValueError):read_receipt(self.path,info["sha256"])
    def test_bad_cursor_geometry_profile_or_lr_fail_without_rng_change(self):
        info=self.advance()
        for change in (dict(binding=replace(self.bind,adapter_sha="3"*64)),
                       dict(binding=replace(self.bind,fixture=False)),
                       dict(geometry=replace(geometry(),half_lives=(1,3,19,256))),
                       dict(config={**self.config,"lr":.002})):
            before=pack_rng(self.device)
            with self.assertRaises((ValueError,RuntimeError)):self.restore(info,**change)
            self.assertTrue(eq_nested(before,pack_rng(self.device)))
        bad=dict(self.plan.state(1));bad["assistant_tokens"]+=1
        with self.assertRaises(ValueError):self.plan.validate(bad)
        with self.assertRaises(ValueError):self.plan.validate({**self.plan.state(1),"cursor":True})
        with self.assertRaises(ValueError):self.plan.state(3)
    def test_corrupted_payload_even_with_matching_receipt(self):
        info=self.advance();path=self.path/f"tempo-{info['slot']}.pt"
        payload=checked_load(path,root=self.path,sha256=info["sha256"],max_bytes=16*1024**2)
        for field in ("exp_avg","exp_avg_sq","step","rng"):
            bad=deepcopy(payload)
            v=bad["optimizer"]["value.weight"]
            if field=="exp_avg":v[field][0,0]=float("nan")
            elif field=="exp_avg_sq":v[field][0,0]=-1
            elif field=="step":v[field].fill_(4.)
            else:bad["rng"]["cpu"]=torch.ones(2,dtype=torch.uint8)
            new={**info,"sha256":torch_state(path,bad)};json_state(self.path/"latest.json",new)
            before=pack_rng(self.device)
            with self.assertRaises((ValueError,RuntimeError,TypeError)):self.restore(new)
            self.assertTrue(eq_nested(before,pack_rng(self.device)))
        # Truly tampered content with old pinned SHA must fail before loading.
        with self.assertRaises(ValueError):self.restore(info)
    def test_two_slot_commit_failure_preserves_last_good(self):
        info=self.advance();old=(self.path/"latest.json").read_bytes()
        optimize_row(self.net,self.head,self.s,self.o,self.plan.rows[1],4)
        with patch("nexus.tempo_train_state.json_state",side_effect=OSError("interruption")):
            with self.assertRaises(OSError):commit(self.path,self.s,self.bind,self.o,self.config,self.plan,2,info["slot"])
        self.assertEqual((self.path/"latest.json").read_bytes(),old)
        self.restore(info)
        with self.assertRaises(ValueError):open_run(self.path,False)
        with open_run(self.path,True):
            with self.assertRaises(RuntimeError):open_run(self.path,True)

class CLITests(unittest.TestCase):
    def test_real_long_segmented_tiny_backbone_training(self):
        # The actual Tiny 14-block forward crosses native 2048 capacity.
        net,head,_,_,rows,_=_load_fixture("head")
        peft.training(net,False);net.eval().requires_grad_(False);head.eval().requires_grad_(False)
        ids,start=rows[-1]
        self.assertGreater(len(ids)-1,2048)
        side=TempoTrace(TempoConfig(24,7,(1,4,19,256),64));opt=make_optimizer(side,.001)
        original=snapshot(net,head)
        loss,count=optimize_row(net,head,side,opt,(ids,start),4)
        self.assertTrue(torch.isfinite(torch.tensor(loss)));self.assertEqual(count,len(ids)-start)
        self.assertTrue(eq_nested(original,snapshot(net,head)))
    def test_real_cli_subprocess_fresh_resume_exact_all_modes(self):
        release_sha=hashlib.sha256((HOME.parent/"RELEASE_SOURCE_MANIFEST.json").read_bytes()).hexdigest()
        patch_sha=hashlib.sha256((HOME.parent/"NEXUS_PATCH_MANIFEST.json").read_bytes()).hexdigest()
        if json.loads((HOME.parent/"RELEASE_SOURCE_MANIFEST.json").read_text())["revision"]!="N26":
            with self.assertRaisesRegex(ValueError,"separate exact N26-R2"):verify_source(release_sha,patch_sha)
            return
        verify_source(release_sha,patch_sha)
        runs=RUN_HOME;runs.mkdir(exist_ok=True)
        deadline=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat()
        def execute(path,mode,steps,resume=None,extra=(),expect=True):
            cmd=[sys.executable,"-B","-m","nexus.tempo_train","--fixture",mode,"--run",path.name,"--release-manifest-sha",release_sha,"--patch-manifest-sha",patch_sha,
                 "--query-chunk","2","--context","512","--block","8","--max-steps",str(steps),
                 "--deadline",deadline,"--threads","1"]
            if resume:cmd+=["--resume-sha",resume]
            result=subprocess.run(cmd+list(extra),cwd=HOME.parent,capture_output=True,text=True,timeout=160)
            if expect:
                self.assertEqual(result.returncode,0,result.stderr)
                return json.loads((path/"latest.json").read_text())
            self.assertNotEqual(result.returncode,0,result.stdout+"\n"+result.stderr)
        for mode in ("head","lora","qlora"):
            with tempfile.TemporaryDirectory(prefix="qa_t2_resume_",dir=runs) as r, tempfile.TemporaryDirectory(prefix="qa_t2_direct_",dir=runs) as d:
                r,d=Path(r).resolve(),Path(d).resolve()
                old=execute(r,mode,2);receipt=(r/"latest.json").read_bytes()
                # Wrong hash, changed chunk geometry, and STOP leave receipt untouched.
                if mode=="head":
                    execute(r,mode,4,"0"*64,expect=False)
                    execute(r,mode,4,old["sha256"],("--query-chunk","4"),expect=False)
                    (r/"STOP").touch()
                    execute(r,mode,4,old["sha256"],expect=False)
                    self.assertEqual((r/"latest.json").read_bytes(),receipt)
                    (r/"STOP").unlink()
                done=execute(r,mode,4,old["sha256"])
                direct=execute(d,mode,4)
                def read(p,info):return checked_load(p/f"tempo-{info['slot']}.pt",root=p,sha256=info["sha256"],max_bytes=16*1024**2)
                self.assertTrue(eq_nested(read(r,done),read(d,direct)),mode)
                self.assertEqual(done["sampler"]["cursor"],4)
                self.assertTrue(done["run"]["fixture"])
                self.assertTrue(read(r,done)["side"]["binding"]["fixture"])

if __name__=="__main__":unittest.main()
