"""Loss-only retrieval supervision correctness. Synthetic fixtures, no scores."""
import copy
import math
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import torch
from torch import nn
from . import grounding as g,curriculum as c,base,peft,engine,train
from .fixture import Tiny,create
from .head import NexusHead,Config
from .engine import Execution,accumulate_step,optimize_step
from .chunks import PROFILE as SEGMENT_PROFILE
from .train import HOME,save_state,load_state


def example(i,width=256,seed=614):
    record,row=c.make_record(seed,i,width)
    return record,row,g.annotate(record,row)


def batch():
    extract,ex,em=example(0)
    compose,co,cm=example(2)
    absent,ab,am=example(1)
    prefix=base.prompt("QA-only natural fixture")
    general=(prefix+[4]*9+[7376,30001],len(prefix))
    return [ex,co,ab,general],(em,cm,am,None)


def setup(mode):
    torch.manual_seed(614)
    net=Tiny().requires_grad_(False)
    spec=peft.Spec.create(mode,4,8.,0.,"all",14)
    if mode=="qlora":
        packed=peft.make_cache(net)
        peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
    else:peft.attach(net,spec)
    peft.training(net,True)
    h=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy="source")
    with torch.no_grad():h.output.weight.normal_(std=.03)
    opt=torch.optim.AdamW(list(h.parameters())+peft.trainable(net),lr=.001)
    execution=Execution(peft_train=mode!="head",backbone_mode="grouped",microbatch=1,query_chunk=4,retrieval_weight=.05)
    profile,quant=peft.metadata(net)
    cfg=dict(fixture=True,peft=profile,quantized=quant,residual=peft.residual_id(net),
        geometry=execution.geometry(),copy_policy="source",segments=SEGMENT_PROFILE,
        retrieval_supervision=dict(profile=g.PROFILE,weight=.05,implementation_sha=g.implementation_sha()))
    return net,h,opt,execution,cfg


class MappingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)

    def test_exact_v2_span_transition_mapping_ordered_and_skip(self):
        for width in (256,384,3072):
            for i in range(20):
                record,row,meta=example(i,width)
                if record["task"] not in ("extract","compose"):
                    self.assertIsNone(meta);continue
                self.assertIsNotNone(meta)
                ids,start=row
                self.assertEqual(meta["query"],start-1)
                self.assertEqual(meta["row_sha"],c.digest(row))
                self.assertEqual(meta["task"],record["task"])
                context=c.context_text(record);encoding=base.TOKEN.encode(context)
                for span,indices in zip(record["source_spans"],meta["groups"]):
                    doc=next(d for d in record["docs"] if d["doc_id"]==span["doc_id"])
                    textoff=context.index("["+doc["doc_id"]+"] "+doc["text"])+len(doc["doc_id"])+3
                    a=textoff+span["char_start"];b=textoff+span["char_end"]
                    gold=[j+1 for j,(x,y) in enumerate(encoding.offsets) if x<b and y>a]
                    self.assertEqual(indices,gold)
                    for j in indices:
                        self.assertLess(j,start-1)
                        self.assertEqual(ids[j+1],encoding.ids[j-1])
                prep=g.prepare_batch([row],[meta],2,"source")
                self.assertEqual(prep.total_groups,2 if record["task"]=="compose" else 1)
                if record["task"]=="compose":
                    self.assertEqual([x[0] for x in prep.per_row[0]],[0,1])
                    self.assertEqual(g.prepare_batch([row],[meta],1,"source").total_groups,0)
                    self.assertEqual(g.prepare_batch([row],[meta],0,"source").total_groups,0)

    def test_future_cross_row_and_empty_labels(self):
        _,row,m=example(0);_,other,_=example(2)
        with self.assertRaises(ValueError):g.prepare_batch([other],[m],2,"source")
        record,_,_=example(0)
        wrong=(row[0][:row[1]]+base.TOKEN.encode("wrong-value").ids+[7376,30001],row[1])
        with self.assertRaisesRegex(ValueError,"prompt/target"):g.annotate(record,wrong)
        bad=copy.deepcopy(m);bad["groups"]=[[len(row[0])-2,999999,-1]]
        self.assertEqual(g.prepare_batch([row],[bad],2,"source").total_groups,0)
        mixed=copy.deepcopy(m);mixed["groups"]=[m["groups"][0]+[len(row[0])-2]]
        p=g.prepare_batch([row],[mixed],2,"source")
        self.assertEqual(p.per_row[0][0][1],tuple(m["groups"][0]))
        with self.assertRaises(ValueError):g.prepare_batch([row],[m],2,"all")

    def test_marginal_groups_grad_and_masked_extreme(self):
        a=torch.tensor([[[1000.,999.,-2000.,998.,5000.]],[[4.,3.,100.,2.,-80.]]],requires_grad=True)
        b=torch.tensor([[[1.,5.,500.,4.,1000.]],[[9.,8.,80.,7.,1000.]]],requires_grad=True)
        visible=torch.tensor([[True,True,False,True,False]])
        groups=((0,(1,)),(1,(3,)))
        loss,count=g.marginal_loss((a,b),visible,groups)
        expected=(torch.logsumexp(a[:,:,[0,1,3]],-1)-a[:,:,1]).mean()+(torch.logsumexp(b[:,:,[0,1,3]],-1)-b[:,:,3]).mean()
        torch.testing.assert_close(loss,expected)
        self.assertEqual(count,2);loss.backward()
        for x in (a,b):
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.equal(x.grad[:,:,[2,4]],torch.zeros_like(x.grad[:,:,[2,4]])))
        z,n=g.marginal_loss((a,b),visible,((0,(2,4,99)),))
        self.assertEqual(n,0);self.assertEqual(z.item(),0.)
        z,n=g.marginal_loss((a,b),torch.zeros_like(visible),groups)
        self.assertEqual(n,0);self.assertEqual(z.item(),0.)

    def test_trace_oracle_does_not_change_forward_or_future_loss(self):
        _,row,meta=example(2);ids,start=row
        tokens=torch.tensor(ids[:-1])
        cfg=Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384)
        h=torch.randn(len(tokens),24,requires_grad=True)
        head=NexusHead(cfg,copy_policy="source")
        with torch.no_grad():head.output.weight.normal_(std=.03)
        before,_=head.rows(h,tokens,torch.tensor([start-1]))
        bank=head.transitions(h,tokens)
        scores,visible=head.retrieval_trace(h,tokens,torch.tensor([start-1]),bank)
        groups=g.prepare_batch([row],[meta],2,"source").per_row[0]
        loss,count=g.marginal_loss(scores,visible,groups)
        other_groups=((0,(1,)),(1,(2,)))
        different,_=g.marginal_loss(scores,visible,other_groups)
        self.assertFalse(torch.equal(loss,different))
        after,_=head.rows(h,tokens,torch.tensor([start-1]))
        for a,b in zip(before,after):torch.testing.assert_close(a,b,rtol=0,atol=0)
        future=h.detach().clone();future[start:]=torch.randn_like(future[start:])*100
        ts=tokens.clone();ts[start:]=torch.randint(1,30,(len(ts)-start,))
        tr,v2=head.retrieval_trace(future,ts,torch.tensor([start-1]),head.transitions(future,ts))
        f2,n2=g.marginal_loss(tr,v2,groups)
        self.assertEqual(count,n2);torch.testing.assert_close(loss,f2,rtol=0,atol=0)
        loss.backward()
        self.assertTrue(torch.equal(h.grad[start:],torch.zeros_like(h.grad[start:])))
        self.assertGreater(head.query.weight.grad.abs().sum().item(),0.)
        self.assertGreater(head.key.weight.grad.abs().sum().item(),0.)


class ObjectiveTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_microbatch_and_query_chunk_exact_group_denominator(self):
        rows,meta=batch()
        count=sum(len(ids)-s for ids,s in rows)
        for mode in ("head","lora","qlora"):
            net,head,_,execution,_=setup(mode)
            other,h2=copy.deepcopy(net),copy.deepcopy(head)
            ex2=Execution(peft_train=mode!="head",backbone_mode="grouped",microbatch=2,query_chunk=8,activation_checkpoint=True,retrieval_weight=.05)
            p=g.prepare_batch(rows,meta,2,"source")
            self.assertEqual(p.total_groups,3) # 1 extract + 2 ordered composition
            a=accumulate_step(net,head,rows,"cpu",execution,count,retrieval=p)
            b=accumulate_step(other,h2,rows,"cpu",ex2,count,retrieval=p)
            torch.testing.assert_close(a,b,rtol=2e-5,atol=2e-6)
            for x,y in zip((*net.parameters(),*head.parameters()),(*other.parameters(),*h2.parameters())):
                if x.requires_grad:
                    if x.grad is None:self.assertIsNone(y.grad)
                    else:torch.testing.assert_close(x.grad,y.grad,rtol=2e-4,atol=4e-6)
                else:self.assertIsNone(x.grad);self.assertIsNone(y.grad)

    def test_lambda_zero_exact_and_parameter_count_unchanged(self):
        rows,meta=batch()
        initial=setup("head")
        a=initial
        b=setup("head")
        for state in (a,b):state[3].retrieval_weight=0.
        n0=sum(p.numel() for p in a[1].parameters())
        self.assertEqual(n0,3581)
        loss1,count1=optimize_step(a[0],a[1],a[2],rows,"cpu",a[3])
        # Deliberately malformed metadata must be completely ignored at zero.
        loss2,count2=optimize_step(b[0],b[1],b[2],rows,"cpu",b[3],retrieval_metadata={"oracle":"ignored"})
        self.assertEqual((loss1,count1),(loss2,count2))
        for x,y in zip(a[1].parameters(),b[1].parameters()):torch.testing.assert_close(x,y,rtol=0,atol=0)
        self.assertEqual(sum(p.numel() for p in b[1].parameters()),n0)

    def test_oom_retry_same_group_plan_and_row_cursor(self):
        rows,meta=batch()
        model=nn.Linear(1,1,bias=False).requires_grad_(False).eval()
        head=NexusHead(Config(width=1,heads=1,head_dim=1,vocab=31),copy_policy="source")
        opt=torch.optim.SGD(head.parameters(),lr=.01)
        # optimize_step only needs head.refine_steps/copy_policy and opt params;
        # induce OOM before step without a real CUDA allocation.
        calls=[]
        def accumulate(*args,**kw):
            calls.append(kw["retrieval"])
            for p in head.parameters():p.grad=torch.ones_like(p)
            if len(calls)==1:raise torch.cuda.OutOfMemoryError("synthetic replay")
            return head.match.new_tensor(1.)
        execution=Execution(microbatch=2,retrieval_weight=.05)
        with patch.object(engine,"accumulate_step",side_effect=accumulate),patch.object(torch.cuda,"empty_cache"),patch.object(opt,"step",wraps=opt.step) as step:
            optimize_step(model,head,opt,rows,"cuda",execution,retrieval_metadata=meta)
        self.assertEqual(step.call_count,1)
        self.assertEqual(len(calls),2);self.assertIs(calls[0],calls[1]);self.assertEqual(calls[0].total_groups,3)
        self.assertEqual(execution.microbatch,1)

    def test_actual_head_lora_qlora_checkpoint_resume(self):
        rows,meta=batch()
        for mode in ("head","lora","qlora"):
            net,head,opt,execution,cfg=setup(mode)
            a,count=optimize_step(net,head,opt,rows,"cpu",execution,retrieval_metadata=meta)
            self.assertTrue(math.isfinite(a));self.assertEqual(execution.last_retrieval_groups,3)
            with tempfile.TemporaryDirectory(prefix="retrieval_qa_",dir=HOME) as dn:
                path=Path(dn).resolve()
                save_state(path,head,opt,cfg,1,count,base_model=net)
                rn,rh,ro,re,rcfg=setup(mode)
                self.assertEqual(load_state(path,rh,optimizer=ro,configuration=rcfg,base_model=rn,allow_fixture=True),(1,count))
                bad=copy.deepcopy(rcfg);bad["retrieval_supervision"]["weight"]=.1
                with self.assertRaises(ValueError):load_state(path,rh,optimizer=ro,configuration=bad,base_model=rn,allow_fixture=True)
                b,c1=optimize_step(net,head,opt,rows,"cpu",execution,retrieval_metadata=meta)
                d,c2=optimize_step(rn,rh,ro,rows,"cpu",re,retrieval_metadata=meta)
                self.assertEqual((b,c1),(d,c2))
                for x,y in zip((*net.parameters(),*head.parameters()),(*rn.parameters(),*rh.parameters())):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
                self.assertTrue(all(p.grad is None for p in rn.parameters() if not p.requires_grad))

    def test_sampler_annotation_plan_and_n5_manifest_compatibility(self):
        prefix=base.prompt("Natural QA fixture")
        src=[(prefix+[4]*(3+i)+[7376,30001],len(prefix)) for i in range(12)]
        s=c.Sampler(src,"fixture",256,614,fixture=True)
        prior=copy.deepcopy(s.manifest);prior["generator_sha"]=c.N5_GENERATOR_SHA
        prior["sha256"]=c.digest({k:v for k,v in prior.items() if k!="sha256"})
        s.adopt_compatible_manifest(prior)
        a=s.plan(3,1)
        b=s.plan(3,1,annotator=g.annotate)
        self.assertEqual(a.rows,b.rows);self.assertEqual(a.state,b.state)
        self.assertEqual(len(b.annotations),len(b.rows))
        self.assertTrue(any(x is not None for x in b.annotations))
        bad=copy.deepcopy(b)
        for m in bad.annotations:
            if m is not None:m["query"]+=1;break
        with self.assertRaises(ValueError):s.commit(bad,bad.targets)
        s.commit(b,b.targets)
        r=c.Sampler(src,"fixture",256,614,fixture=True)
        r.adopt_compatible_manifest(prior);r.restore(s.snapshot(),1,b.targets)
        self.assertEqual(s.plan(3,2,annotator=g.annotate),r.plan(3,2,annotator=g.annotate))
        golden=[(614,0,256,"0e1fe1dceec467477d80d03d38836d2106a66345c037871b7787fdf71b707273","24ff8e903b4c4cbda4983eeba538fa2c065885d65b6fcb86d7667d5253958c1a"),
                (614,1,256,"b2fd983f87478f451eb7b5561c72326ad69c66bc444b24bcb6d10ebbfa0e254b","108013ef2fd3f3c4cf2ab5509a37f29bc35ccbea654a1ffc313edd3f06e2554a"),
                (20261224,2,384,"67926b0685789c35f0600d95e7afe34e098218a763a2b1cd7b23532c5d35135f","23df2637ee3bf9ae7a07ee4b81da257a468dbf53b12642bd8dfedd32bb6be9bd"),
                (614,9,3072,"12676e9c36e895dc5bfa232564db51b41c5f4ab897603e1fcd6216ffbef6b0de","85e878eb9def6721165895ca1942fd540047b1bbc4fef230fe03e41d36a8a8e9")]
        for seed,i,width,rid,rowhash in golden:
            record,row=c.make_record(seed,i,width)
            self.assertEqual(record["record_id"],rid);self.assertEqual(c.digest(row),rowhash)

if __name__=="__main__":unittest.main(verbosity=2)
