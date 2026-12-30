"""Frozen-prior final-mixture KL functional and gradient tests, no model score."""
import copy
from contextlib import ExitStack
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from torch import nn
import torch.nn.functional as F
from . import retention as r,grounding as g,base,peft,engine,curriculum as c,train
from .engine import Execution,optimize_step,accumulate_step,teacher_hidden_group
from .encoder import forward
from .test_grounding_loss import setup,batch
from .train import HOME,save_state,load_state,teacher_contract,read_checkpoint
from .test_curriculum import real_fixture
from .fixture import Tiny,frozen_copy
from .head import NexusHead,Config


def combined():
    rows,meta=batch()
    prefix=base.prompt("Additional long natural QA fixture")
    rows.append((prefix+[6,8,7]*17+[7376,30001],len(prefix)))
    return rows,meta+(None,)


def profile(mode,weight=.03):
    return dict(profile=r.PROFILE,weight=weight,implementation_sha=r.implementation_sha(),
                prior="nf4-pinned-prior" if mode=="qlora" else "dense-pilot20-prior",
                position_limit=r.POSITION_LIMIT,chunk=r.CHUNK,scope="general-no-context",anchor="replaced")


class RetentionTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def test_logical_position_cap_and_source_rows_excluded(self):
        rows,_=combined()
        p=r.prepare_batch(rows)
        self.assertEqual(p.total_positions,16)
        self.assertEqual(p.per_row[:3],((),(),()))  # extract, compose, absent
        for row,positions in zip(rows,p.per_row):
            self.assertTrue(all(row[1]-1<=pos<len(row[0])-1 for pos in positions))
        self.assertEqual(p,r.prepare_batch(rows))
        self.assertEqual(sum(map(len,p.per_row)),p.total_positions)

    def test_exact_mixed_distribution_kl_and_zero_teacher_mass(self):
        logp=torch.randn(3,31).log_softmax(-1)
        student=r.log_mixture(logp,torch.empty(3,0),torch.full((3,1),-torch.inf),torch.zeros(3,1),torch.empty(0,dtype=torch.long))
        torch.testing.assert_close(student,logp,rtol=0,atol=0)
        self.assertEqual(r.kl_sum(logp,student).item(),0.)
        gate=torch.tensor([[.2],[.4],[.0]])
        ptr=torch.rand(3,4).softmax(-1)
        successors=torch.tensor([1,4,1,29])
        actual=r.log_mixture(logp,ptr.log(),gate.log(),torch.log1p(-gate),successors)
        dense=logp.exp()*(1-gate)
        dense.scatter_add_(1,successors[None,:].expand(3,-1),gate*ptr)
        torch.testing.assert_close(actual.exp(),dense,rtol=1e-5,atol=1e-7)
        torch.testing.assert_close(actual.exp().sum(-1),torch.ones(3))
        teacher=torch.tensor([[0.,-1000.,-1000.]],requires_grad=True)
        s=torch.tensor([[-2.,-3.,-4.]],requires_grad=True)
        loss=r.kl_sum(teacher,s)
        self.assertEqual(loss.item(),2.)
        loss.backward()
        self.assertIsNone(teacher.grad)
        torch.testing.assert_close(s.grad,torch.tensor([[-1.,0.,0.]]))

    def test_log_space_extreme_copy_and_direct_reader_parity(self):
        # Positive subnormal pointer mass (and even lower raw scores) cannot
        # acquire a false normal-min floor; gradients are bounded in score
        # space unlike derivative of log of the rounded FP32 probability.
        logits=torch.tensor([[0.,-103.2789299,-250.,-104.,-900.]],requires_grad=True)
        ptr=logits.log_softmax(-1)
        successors=torch.tensor([0,1,2,1,0])
        vocab=torch.tensor([[0.,-150.,-300.]]).log_softmax(-1)
        log_gate=torch.tensor([[math.log(.5)]],requires_grad=True)
        student=r.log_mixture(vocab,ptr,log_gate,torch.log1p(-log_gate.exp()),successors)
        reference=vocab.double().exp()*.5
        reference.scatter_add_(1,successors[None,:],logits.detach().double().softmax(-1)*.5)
        torch.testing.assert_close(student,reference.log().float(),rtol=0,atol=2e-5)
        loss=r.kl_sum(torch.tensor([[-1000.,0.,-1000.]]),student)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertTrue(torch.isfinite(log_gate.grad).all())
        for policy in ("all","source"):
            tokens=torch.tensor(base.prompt("Which code?","Code=green.")+[4,5,6])
            hidden=torch.randn(len(tokens),24,requires_grad=True)
            head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy=policy)
            with torch.no_grad():head.copy_gate.bias.zero_();head.output.weight.normal_(std=.03)
            bank=head.transitions(hidden,tokens)
            positions=torch.tensor([0,len(tokens)-2,len(tokens)-1])
            ref,ptr,gate=head.rows_from_bank(hidden,tokens,positions,bank)
            modified,logptr,loggate,loggen=head.rows_from_bank(hidden,tokens,positions,bank,log_pointer=True)
            torch.testing.assert_close(modified,ref,rtol=0,atol=0)
            torch.testing.assert_close(logptr.exp(),ptr,rtol=1e-5,atol=2e-7)
            torch.testing.assert_close(loggate.exp(),gate,rtol=1e-5,atol=2e-7)
            torch.testing.assert_close(loggen.exp(),1-gate,rtol=1e-5,atol=2e-7)
            log_vocab=torch.randn(3,30003).log_softmax(-1)
            mix=r.log_mixture(log_vocab,logptr,loggate,loggen,bank.successors)
            dense=log_vocab.exp()*(1-gate)
            dense.scatter_add_(1,bank.successors[None,:].expand(3,-1),gate*ptr)
            torch.testing.assert_close(mix.exp(),dense,rtol=2e-5,atol=2e-7)
            self.assertTrue(torch.isfinite(mix).all())
            r.kl_sum(log_vocab,mix).backward()
            self.assertTrue(torch.isfinite(hidden.grad).all())

    def test_teacher_bypasses_active_adapters_without_rng_mode_leak(self):
        prefix=base.prompt("Natural QA fixture")
        row=(prefix+[4,5,6,7376,30001],len(prefix))
        ids=torch.tensor([row[0][:-1]])
        positions=r.prepare_batch([row]).per_row
        for mode in ("lora","qlora"):
            model,head,opt,execution,cfg=setup(mode)
            prior=copy.deepcopy(model)
            peft.training(prior,False)
            with torch.no_grad():
                for m in model.modules():
                    if isinstance(m,peft.LoRALinear):
                        m.B.normal_(std=.05)
                        m.dropout.p=.2
            active=[m for m in model.modules() if isinstance(m,peft.LoRALinear)]
            self.assertTrue(all(m.training and m.dropout.training for m in active))
            rng=torch.get_rng_state().clone()
            teacher=teacher_hidden_group(model,[row],positions,"cpu",execution)[0]
            self.assertTrue(torch.equal(torch.get_rng_state(),rng))
            self.assertFalse(teacher.requires_grad)
            self.assertTrue(all(m.training and m.dropout.training for m in active))
            self.assertFalse(peft._TEACHER.get())
            with torch.no_grad():
                expected=forward(prior,ids,2,use_grouped=True)[0][0,list(positions[0])].float()
            torch.testing.assert_close(teacher,expected,rtol=0,atol=0)
            with torch.no_grad(),self.assertRaises(RuntimeError):
                with peft.frozen_teacher():
                    raise RuntimeError("synthetic interrupt")
            self.assertFalse(peft._TEACHER.get())
            with self.assertRaises(ValueError):
                with peft.frozen_teacher():pass

    def test_combined_logical_gradients_all_modes(self):
        rows,meta=combined()
        rt=g.prepare_batch(rows,meta,2,"source")
        teacher=r.prepare_batch(rows)
        count=sum(len(ids)-s for ids,s in rows)
        self.assertEqual(rt.total_groups,3);self.assertEqual(teacher.total_positions,16)
        for mode in ("head","lora","qlora"):
            net,head,_,execution,_=setup(mode)
            execution.teacher_weight=.03
            other,h2=copy.deepcopy(net),copy.deepcopy(head)
            ex2=Execution(peft_train=mode!="head",backbone_mode="grouped",microbatch=2,
                          query_chunk=8,activation_checkpoint=True,retrieval_weight=.05,teacher_weight=.03)
            a=accumulate_step(net,head,rows,"cpu",execution,count,retrieval=rt,teacher=teacher)
            b=accumulate_step(other,h2,rows,"cpu",ex2,count,retrieval=rt,teacher=teacher)
            torch.testing.assert_close(a,b,rtol=2e-5,atol=3e-6)
            for x,y in zip((*net.parameters(),*head.parameters()),(*other.parameters(),*h2.parameters())):
                if x.requires_grad:
                    if x.grad is None:self.assertIsNone(y.grad)
                    else:torch.testing.assert_close(x.grad,y.grad,rtol=3e-4,atol=6e-6)
                else:self.assertIsNone(x.grad);self.assertIsNone(y.grad)
            self.assertFalse(peft._TEACHER.get())

    def test_actual_combined_checkpoint_resume_all_modes(self):
        rows,meta=combined()
        for mode in ("head","lora","qlora"):
            net,head,opt,execution,cfg=setup(mode)
            execution.teacher_weight=.03;cfg["teacher_retention"]=profile(mode)
            frozen_state=frozen_copy(net)
            loss,count=optimize_step(net,head,opt,rows,"cpu",execution,retrieval_metadata=meta)
            self.assertTrue(math.isfinite(loss));self.assertEqual(execution.last_retrieval_groups,3);self.assertEqual(execution.last_teacher_positions,16)
            with tempfile.TemporaryDirectory(prefix="teacher_qa_",dir=HOME) as dn:
                path=Path(dn).resolve()
                save_state(path,head,opt,cfg,1,count,base_model=net)
                rn,rh,ro,re,rcfg=setup(mode);re.teacher_weight=.03;rcfg["teacher_retention"]=profile(mode)
                self.assertEqual(load_state(path,rh,optimizer=ro,configuration=rcfg,base_model=rn,allow_fixture=True),(1,count))
                a,b=optimize_step(net,head,opt,rows,"cpu",execution,retrieval_metadata=meta)
                d,e=optimize_step(rn,rh,ro,rows,"cpu",re,retrieval_metadata=meta)
                self.assertEqual((a,b),(d,e))
                for x,y in zip((*net.parameters(),*head.parameters()),(*rn.parameters(),*rh.parameters())):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                for key,value in frozen_state.items():
                    self.assertTrue(torch.equal(value,net.state_dict()[key]),key)
                    self.assertTrue(torch.equal(value,rn.state_dict()[key]),key)
                bad=copy.deepcopy(rcfg);bad["teacher_retention"]["weight"]=.06
                with self.assertRaises(ValueError):load_state(path,rh,optimizer=ro,configuration=bad,base_model=rn,allow_fixture=True)
        with self.assertRaises(ValueError):
            teacher_contract(dict(peft=peft.metadata(setup("qlora")[0])[0],teacher_retention=profile("head")))

    def test_combined_oom_retry_same_positions_and_groups(self):
        rows,meta=combined()
        net,head,opt,execution,cfg=setup("head")
        execution.teacher_weight=.03;execution.microbatch=2
        calls=[]
        def accumulate(*args,**kw):
            calls.append((kw["retrieval"],kw["teacher"]))
            for p in head.parameters():p.grad=torch.ones_like(p)
            if len(calls)==1:raise torch.cuda.OutOfMemoryError("synthetic teacher retry")
            return head.match.new_tensor(1.)
        with patch.object(engine,"accumulate_step",side_effect=accumulate),patch.object(torch.cuda,"empty_cache"),patch.object(opt,"step",wraps=opt.step) as step:
            optimize_step(net,head,opt,rows,"cuda",execution,retrieval_metadata=meta)
        self.assertEqual(step.call_count,1)
        self.assertIs(calls[0][0],calls[1][0]);self.assertIs(calls[0][1],calls[1][1])
        self.assertEqual(calls[0][0].total_groups,3);self.assertEqual(calls[0][1].total_positions,16)

    def test_grounded_smoke_really_crosses_encoder_boundary(self):
        # Default seed's first candidate is shorter than 2048 despite cap3072.
        _,first=c.make_record(20261224,0,3072)
        self.assertLessEqual(len(first[0])-1,2048)
        for seed in (20261224,614,2718):
            row,meta=train.grounded_smoke_row(seed,3072,need_long=True,need_retrieval=True)
            self.assertGreater(len(row[0])-1,2048);self.assertLessEqual(len(row[0])-1,3072)
            self.assertEqual(g.prepare_batch([row],[meta],0,"source").total_groups,1)
            self.assertEqual((row,meta),train.grounded_smoke_row(seed,3072,need_long=True,need_retrieval=True))
        with self.assertRaisesRegex(RuntimeError,"No grounded smoke fixture"):
            train.grounded_smoke_row(614,256,need_long=True,need_retrieval=True)

    def test_train_cli_both_objectives_and_resume(self):
        # Actual CLI training path. Only unavailable real weights/corpus and
        # private QA run destination are substituted; sampler, optimizer,
        # aux plans and persistent receipts are the real implementations.
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n6_cli_",dir=HOME) as dn:
            path=Path(dn).resolve()/"qa_run"
            source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
            def prepared(root,split):
                self.assertEqual(split,"train")
                return source,base.TRAIN_SHA
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):return sampler_cls(*args,**kw,fixture=True)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=["nexus.train","--run","fixture","--device","cpu","--curriculum","grounded-v2",
                  "--copy-policy","source","--context","256","--batch","3","--max-steps","1",
                  "--microbatch","1","--threads","2","--backbone-mode","grouped","--hidden-cache-mib","0",
                  "--retrieval-aux",".05","--teacher-kl",".03"]
            def run_cli(resume=False):
                with ExitStack() as stack:
                    for p in (patch("sys.argv",args),patch.object(train,"directory",return_value=path),
                        patch.object(train,"prepared",side_effect=prepared),patch.object(c,"Sampler",side_effect=fixture_sampler),
                        patch.object(train,"NexusHead",side_effect=fixture_head),
                        patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval())):
                        stack.enter_context(p)
                    if resume:
                        stack.enter_context(patch.object(train,"adapter_info",side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]))
                        stack.enter_context(patch.object(train,"read_checkpoint",side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)))
                    optimize=stack.enter_context(patch.object(train,"optimize_step",wraps=optimize_step))
                    train.main()
                    execution=optimize.call_args.args[5]
                    self.assertGreater(execution.last_teacher_positions,0)
                    return execution.last_retrieval_groups
            self.assertGreater(run_cli(),0)
            info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck["step"],1)
            self.assertEqual(ck["training"]["teacher_retention"],profile("head"))
            self.assertEqual(ck["training"]["retrieval_supervision"],dict(profile=g.PROFILE,weight=.05,implementation_sha=g.implementation_sha()))
            prior=copy.deepcopy(ck["sampler"])
            args[args.index("--max-steps")+1]="2";args.append("--resume")
            run_cli(True)
            info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck["step"],2)
            self.assertEqual(ck["sampler"]["used_real"][:len(prior["used_real"])],prior["used_real"])
            self.assertEqual(ck["training"]["teacher_retention"],profile("head"))
            self.assertEqual(info["sampler"]["run_targets"],ck["targets"])
            self.assertEqual(json.loads((path/"curriculum.json").read_text()),ck["training"]["curriculum"])
            args[args.index("--teacher-kl")+1]=".06"
            args[args.index("--max-steps")+1]="3"
            snapshot=(path/"latest.json").read_bytes() if (path/"latest.json").is_file() else None
            with self.assertRaisesRegex(ValueError,"Resume config differs"):run_cli(True)
            current,unchanged=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(current,info);self.assertEqual(unchanged["step"],2)
            if snapshot is not None:self.assertEqual((path/"latest.json").read_bytes(),snapshot)
            with self.assertRaises(ValueError):read_checkpoint(path)

    def test_teacher_optimizer_cannot_move_frozen_prior(self):
        rows,meta=combined()
        for mode in ("head","lora","qlora"):
            net,head,opt,execution,_=setup(mode);execution.teacher_weight=.03
            prior=net.base.embed.weight
            prior.requires_grad_(True)
            bad=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
            with self.assertRaisesRegex(ValueError,"unfrozen non-LoRA"):
                optimize_step(net,head,bad,rows,"cpu",execution,retrieval_metadata=meta)
            self.assertEqual(len(bad.state),0)
            prior.requires_grad_(False)
            foreign=nn.Parameter(torch.ones(1))
            bad=torch.optim.AdamW(list(head.parameters())+peft.trainable(net)+[foreign],lr=.001)
            with self.assertRaisesRegex(ValueError,"non-adapter parameter"):
                optimize_step(net,head,bad,rows,"cpu",execution,retrieval_metadata=meta)
            self.assertEqual(len(bad.state),0)

    def test_incompatible_teacher_student_profile_fails_before_update(self):
        rows,meta=combined()
        net,head,opt,execution,_=setup("lora")
        execution.teacher_weight=.03;execution.peft_train=False
        with self.assertRaisesRegex(ValueError,"prior/PEFT"):
            optimize_step(net,head,opt,rows,"cpu",execution,retrieval_metadata=meta)
        self.assertEqual(len(opt.state),0)

if __name__=="__main__":unittest.main(verbosity=2)
