"""Shared-depth final-mixture consistency QA, synthetic weights and no benchmark."""
import copy
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F

from . import depth_consistency as d,base,grounding,retention,answerability,counterfactual,engine,train,peft
from .head import NexusHead,Config,SOURCE_READER,LEGACY_READER,SPECIAL
from .engine import Execution,accumulate_row,accumulate_step,optimize_step
from .test_counterfactual import fixture_state,combined
from .fixture import frozen_copy


def rows_for(depth=1):
    rows,sm,rm,pure,cf=combined()
    prepared=d.prepare_batch(rows,depth,2,exclude=pure)
    return rows,sm,rm,pure,cf,prepared


def profile(weight=.03):
    return dict(profile=d.PROFILE,weight=weight,teacher="current-shared-detached",teacher_depth=2,
                scope=d.SCOPE,position_limit=d.POSITION_LIMIT,chunk=d.CHUNK,implementation_sha=d.implementation_sha())


def state(mode,*,depth=1,weight=.03):
    net,h,opt,ex,cfg=fixture_state(mode)
    h.set_refine_steps(depth);ex.depth_weight=weight
    cfg["refine_steps"]=2;cfg["refine_schedule"]="mixed-v1"
    if weight:cfg["depth_consistency"]=profile(weight)
    return net,h,opt,ex,cfg


def toy(policy="source",source=True,depth=1):
    torch.manual_seed(614)
    h=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy=policy,
                reader_policy=SOURCE_READER if policy=="source" else LEGACY_READER)
    h.set_refine_steps(depth)
    with torch.no_grad():
        h.output.weight.normal_(std=.2)
        h.copy_gate.weight.normal_(std=.05)
        h.copy_gate.bias.fill_(.25)
    prefix=base.prompt("What is the code?","Code=violet. Extra facts." if source else "")
    answer=base.TOKEN.encode("Violet, noted.").ids
    ids=prefix+answer+[7376,30001]
    tokens=torch.tensor(ids[:-1])
    hidden=torch.randn(len(tokens),24).requires_grad_()
    matrix=torch.randn(30003,24)*.04
    positions=torch.arange(len(prefix)-1,len(tokens))
    labels=torch.tensor(ids[len(prefix):])
    return h,hidden,tokens,positions,labels,matrix,(ids,len(prefix))


class DepthConsistencyTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def test_exact_content_positions_cap_pure_and_depth2_skip(self):
        rows,_,_,pure,_,p=rows_for(1)
        self.assertEqual(p.total_positions,8)
        self.assertEqual(p,d.prepare_batch(rows,1,2,exclude=pure))
        self.assertEqual(p.student_depth,1)
        all_expected=[]
        for i,((ids,start),excluded) in enumerate(zip(rows,pure)):
            if excluded:self.assertEqual(p.per_row[i],());continue
            all_expected += [(i,j) for j in range(start-1,len(ids)-3)]
            for j in p.per_row[i]:
                self.assertGreaterEqual(j,start-1)
                self.assertNotIn(ids[j+1],SPECIAL)
        actual=[(i,j) for i,qq in enumerate(p.per_row) for j in qq]
        self.assertEqual(actual,[all_expected[i*(len(all_expected)-1)//7] for i in range(8)])
        self.assertEqual(d.prepare_batch(rows,0,2,exclude=pure).per_row,p.per_row)
        self.assertEqual(d.prepare_batch(rows,2,2,exclude=pure).total_positions,0)
        self.assertEqual(d.prepare_batch(rows,1,2,exclude=(True,)*len(rows)).total_positions,0)
        with self.assertRaises(ValueError):d.prepare_batch(rows,1,1,exclude=pure)
        with self.assertRaises(ValueError):d.prepare_batch(rows,0,2,exclude=(False,))
        bad=copy.deepcopy(rows);bad[0][0][0]=42
        with self.assertRaises(ValueError):d.prepare_batch(bad,1,2,exclude=pure)

    def test_detached_nonmutating_teacher_deep_reference_and_no_future(self):
        for policy,source,depth in (("source",True,0),("source",False,1),("all",True,1)):
            head,h,ids,pos,labels,w,row=toy(policy,source,depth)
            w.requires_grad_(True);bank=head.transitions(h,ids);p=pos[:1]
            grad_flags=[]
            def project(x):
                grad_flags.append(torch.is_grad_enabled())
                return F.linear(x,w)
            teacher=d.teacher_logp(head,h,ids,p,bank,project)
            self.assertFalse(teacher.requires_grad);self.assertEqual(grad_flags,[False])
            self.assertEqual(head.refine_steps,depth);self.assertIsNone(h.grad);self.assertIsNone(w.grad)
            self.assertTrue(all(x.grad is None for x in head.parameters()))
            independent=copy.deepcopy(head);independent.set_refine_steps(2)
            with torch.no_grad():
                deepbank=independent.transitions(h.detach(),ids)
                want=d.final_logp(independent,h.detach(),ids,p,deepbank,project)
            torch.testing.assert_close(teacher,want,rtol=0,atol=0)
            torch.testing.assert_close(teacher.exp().sum(-1),torch.ones(1),rtol=1e-5,atol=1e-6)
            # Teacher/student see the same visible causal bank; changing
            # later observations/ordinary content cannot change this query.
            changed=h.detach().clone();changed[p.item()+1:]*=19.
            altered=ids.clone()
            for j in range(p.item()+1,len(altered)):
                if altered[j].item() not in SPECIAL:altered[j]=111
            with torch.no_grad():
                changedbank=head.transitions(changed,altered)
                other=d.teacher_logp(head,changed,altered,p,changedbank,project)
                torch.testing.assert_close(teacher,other,rtol=0,atol=0)
                student=d.final_logp(head,h.detach(),ids,p,bank,project)
                cs=d.final_logp(head,changed,altered,p,changedbank,project)
                torch.testing.assert_close(student,cs,rtol=0,atol=0)
            loss=d.loss_sum(head,h,ids,p,bank,project)
            self.assertTrue(math.isfinite(loss.item()))
            loss.backward()
            self.assertTrue(torch.equal(h.grad[p.item()+1:],torch.zeros_like(h.grad[p.item()+1:])))
            self.assertEqual(head.refine_steps,depth)
            if depth==0:
                self.assertTrue(all(q.grad is None for q in head.state.parameters()))
                self.assertTrue(all(q.grad is None for q in head.update.parameters()))

    def test_direct_joint_nll_and_kl_vs_chunked_proxy_vjp(self):
        for depth in (0,1):
            head,h,tokens,positions,labels,w,row=toy(depth=depth)
            other=copy.deepcopy(head);h2=h.detach().clone().requires_grad_()
            project=lambda z:F.linear(z,w)
            selected=d.prepare_batch([row],depth,2).per_row[0];p=torch.tensor(selected)
            bank=head.transitions(h,tokens)
            exact=head.loss_projected(h,tokens,positions,labels,bank,project,.08)/len(labels)
            exact=exact+d.loss_sum(head,h,tokens,p,bank,project)*(.03/len(selected))
            exact.backward()
            ex=Execution(query_chunk=2,depth_weight=.03,activation_checkpoint=True)
            actual=accumulate_row(other,h2,tokens,positions,labels,project,len(labels),ex,"cpu",depth_positions=selected,depth_total=len(selected))
            torch.testing.assert_close(exact.detach(),actual,rtol=1e-5,atol=1e-6)
            torch.testing.assert_close(h.grad,h2.grad,rtol=8e-5,atol=2e-6)
            for x,y in zip(head.parameters(),other.parameters()):
                if x.grad is None:self.assertIsNone(y.grad)
                else:torch.testing.assert_close(x.grad,y.grad,rtol=1e-4,atol=4e-6)

    def test_all_mode_joint_aux_logical_split_and_state_exclusion(self):
        rows,sm,rm,pure,cf,depth=rows_for(1);n=sum(len(ids)-s for ids,s in rows)
        ret=grounding.prepare_batch(rows,rm,1,"source")
        status=answerability.prepare_batch(rows,sm,"source")
        prior=retention.prepare_batch(rows,exclude=pure)
        counter=counterfactual.prepare_batch(rows,cf,pure)
        for mode in ("head","lora","qlora"):
            net,h,opt,ex,cfg=state(mode);other,h2=copy.deepcopy(net),copy.deepcopy(h)
            ex2=copy.deepcopy(ex);ex2.microbatch=2;ex2.query_chunk=8;ex2.activation_checkpoint=True
            kwargs=dict(retrieval=ret,teacher=prior,status=status,nll_only=pure,counterfactual_plan=counter,depth_plan=depth)
            a=accumulate_step(net,h,rows,"cpu",ex,n,**kwargs)
            b=accumulate_step(other,h2,rows,"cpu",ex2,n,**kwargs)
            torch.testing.assert_close(a,b,rtol=3e-5,atol=3e-6)
            for p,q in zip((*net.parameters(),*h.parameters()),(*other.parameters(),*h2.parameters())):
                if p.grad is None:self.assertIsNone(q.grad)
                else:torch.testing.assert_close(p.grad,q.grad,rtol=4e-4,atol=7e-6)
            self.assertEqual(h.refine_steps,1)
            self.assertEqual(depth.per_row[-2:],((),()))

    def test_actual_checkpoint_exact_resume_all_modes_and_profile_change_refusal(self):
        rows,sm,rm,pure,cf,_=rows_for()
        kw=dict(retrieval_metadata=rm,status_metadata=sm,nll_only=pure,counterfactual_metadata=cf)
        for mode in ("head","lora","qlora"):
            net,h,opt,ex,cfg=state(mode)
            freeze=frozen_copy(net)
            result=optimize_step(net,h,opt,rows,"cpu",ex,**kw)
            self.assertEqual(ex.last_depth_positions,8)
            with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_depth_") as dn:
                path=Path(dn).resolve()
                train.save_state(path,h,opt,cfg,1,result[1],base_model=net)
                rn,rh,ro,re,rc=state(mode)
                self.assertEqual(train.load_state(path,rh,optimizer=ro,configuration=rc,base_model=rn,allow_fixture=True),(1,result[1]))
                wrong=copy.deepcopy(rc);wrong["depth_consistency"]["weight"]=.06
                with self.assertRaises(ValueError):train.load_state(path,rh,optimizer=ro,configuration=wrong,base_model=rn,allow_fixture=True)
                h.set_refine_steps(0);rh.set_refine_steps(0)
                actual=optimize_step(net,h,opt,rows,"cpu",ex,**kw)
                resumed=optimize_step(rn,rh,ro,rows,"cpu",re,**kw)
                self.assertEqual(actual,resumed)
                for x,y in zip((*net.parameters(),*h.parameters()),(*rn.parameters(),*rh.parameters())):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                for k,v in freeze.items():self.assertTrue(torch.equal(v,rn.state_dict()[k]))
        _,_,_,_,cfg=state("head")
        wrong=copy.deepcopy(cfg);wrong["refine_schedule"]="fixed"
        with self.assertRaises(ValueError):train.depth_contract(wrong)
        wrong=copy.deepcopy(cfg);wrong["depth_consistency"]["implementation_sha"]="0"*64
        with self.assertRaises(ValueError):train.depth_contract(wrong,for_save=True)

    def test_depth2_and_zero_extra_exact_no_teacher_forward(self):
        rows,sm,rm,pure,cf,_=rows_for()
        kw=dict(retrieval_metadata=rm,status_metadata=sm,nll_only=pure,counterfactual_metadata=cf)
        for mode in ("head","lora","qlora"):
            a,h,o,e,_=state(mode,depth=2,weight=.03)
            b,j,u,f,_=state(mode,depth=2,weight=0)
            with patch.object(d,"loss_sum",side_effect=AssertionError("full depth must not call teacher")):
                x=optimize_step(a,h,o,rows,"cpu",e,**kw);y=optimize_step(b,j,u,rows,"cpu",f,**kw)
            self.assertEqual(x,y);self.assertEqual(e.last_depth_positions,0)
            for p,q in zip((*a.parameters(),*h.parameters()),(*b.parameters(),*j.parameters())):torch.testing.assert_close(p,q,rtol=0,atol=0)
        net,h,opt,ex,_=state("head",depth=1,weight=0)
        with patch.object(d,"prepare_batch",side_effect=AssertionError("lambda0 must not prepare")):
            optimize_step(net,h,opt,rows,"cpu",ex,**kw)
        self.assertEqual(ex.last_depth_positions,0)

    def test_oom_retry_reuses_same_logical_depth_plan(self):
        _,_,_,_,_,_=rows_for()
        head,h,ids,pos,labels,w,row=toy()
        rows=[row,row]
        net,h,opt,ex,_=state("head")
        ex.retrieval_weight=ex.teacher_weight=ex.status_weight=ex.counterfactual_weight=0.
        # Status diagnostic head mismatch would intentionally reject, so use
        # a plain source head for this isolated logical retry fixture.
        h=NexusHead(h.cfg,copy_policy="source",reader_policy=SOURCE_READER);h.set_refine_steps(1)
        opt=torch.optim.SGD(h.parameters(),lr=.001);ex.microbatch=2
        seen=[]
        def accumulate(*a,**kw):
            seen.append(kw["depth_plan"])
            for p in h.parameters():p.grad=torch.ones_like(p)
            if len(seen)==1:raise torch.cuda.OutOfMemoryError("synthetic depth retry")
            return h.match.new_tensor(1.)
        with patch.object(engine,"accumulate_step",side_effect=accumulate),patch.object(torch.cuda,"empty_cache"),patch.object(opt,"step",wraps=opt.step) as one:
            optimize_step(net,h,opt,rows,"cuda",ex)
        self.assertEqual(one.call_count,1);self.assertEqual(len(seen),2);self.assertIs(seen[0],seen[1])
        self.assertEqual(seen[0].total_positions,ex.last_depth_positions)
        self.assertLessEqual(ex.last_depth_positions,d.POSITION_LIMIT)


    def test_actual_mixed_depth_cli_train_resume_and_changed_profile_refused(self):
        import io
        from contextlib import ExitStack
        from . import curriculum
        from .fixture import Tiny
        from .test_state_mix import real_fixture
        from .train import read_checkpoint
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_depth_cli_") as dn:
            path=Path(dn).resolve()/"qa_run"
            source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
            sampler_cls=curriculum.Sampler
            def prepare(_,split):
                self.assertEqual(split,"train");return source,base.TRAIN_SHA
            def fixture_sampler(*a,**kw):
                kw["fixture"]=True;return sampler_cls(*a,**kw)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=["nexus.train","--run","fixture","--device","cpu","--curriculum","grounded-v4","--copy-policy","source",
                  "--reader-policy",SOURCE_READER,"--context","384","--batch","3","--max-steps","2","--seed","17",
                  "--microbatch","1","--threads","2","--backbone-mode","grouped","--hidden-cache-mib","0",
                  "--refine-steps","2","--refine-schedule","mixed-v1","--depth-kl",".03"]
            def launch(resume=False):
                seen=[]
                def step(*a,**kw):
                    result=optimize_step(*a,**kw);head=a[1];ex=a[5]
                    seen.append((head.refine_steps,ex.last_depth_positions));return result
                with ExitStack() as stack:
                    for item in (patch("sys.argv",args),patch.object(train,"directory",return_value=path),patch.object(train,"prepared",side_effect=prepare),
                                 patch.object(curriculum,"Sampler",side_effect=fixture_sampler),patch.object(train,"NexusHead",side_effect=fixture_head),
                                 patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()),
                                 patch.object(train,"optimize_step",side_effect=step),patch("sys.stdout",new_callable=io.StringIO)):
                        stack.enter_context(item)
                    if resume:
                        stack.enter_context(patch.object(train,"adapter_info",side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]))
                        stack.enter_context(patch.object(train,"read_checkpoint",side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)))
                    train.main()
                return seen
            observed=launch()
            self.assertEqual([x[0] for x in observed],[0,1]);self.assertTrue(all(0<x[1]<=8 for x in observed))
            info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck["step"],2);self.assertEqual(ck["training"]["depth_consistency"],profile())
            args[args.index("--max-steps")+1]="3";args.append("--resume")
            self.assertEqual(launch(True),[(2,0)])
            after,_=read_checkpoint(path,allow_fixture=True)
            args[args.index("--depth-kl")+1]="0";args[args.index("--max-steps")+1]="4"
            with self.assertRaisesRegex(ValueError,"Resume config differs"):launch(True)
            self.assertEqual(read_checkpoint(path,allow_fixture=True)[0],after)
            args.remove("--resume");args[args.index("--depth-kl")+1]=".03";args[args.index("--refine-schedule")+1]="fixed"
            with patch("sys.argv",args),patch("sys.stderr",new_callable=io.StringIO),self.assertRaises(SystemExit):train.main()


if __name__=="__main__":unittest.main()
