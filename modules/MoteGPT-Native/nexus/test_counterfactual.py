"""Paired counterfactual final-mixture margin functional QA, not model scores."""
import copy,dataclasses,math,tempfile,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
from . import counterfactual as cf,state_mix as sm,curriculum as c,base,grounding as g,retention as r,answerability as a,engine,train,peft
from .head import NexusHead,Config,SOURCE_READER
from .engine import Execution,accumulate_step,optimize_step,hidden_groups
from .fixture import Tiny,frozen_copy
from .test_answerability import state,data
from .test_grounding_loss import setup
from .test_state_mix import sampler,real_fixture,annotated
from .train import HOME,save_state,load_state,read_checkpoint


def choices():
    mixer=sm.StateMixer(614,384);receipt,rows=mixer._pair(0,384,'en')
    return mixer._choice(receipt,rows,0),mixer._choice(receipt,rows,1)


def profile(weight=.03):
    return dict(profile=cf.PROFILE,weight=weight,margin=cf.MARGIN,scope=cf.SCOPE,implementation_sha=cf.implementation_sha())


def combined():
    rows,status,ret=data();items=choices();rows+= [item.row for item in items]
    status+= (None,None);ret+=(None,None);pure=(False,)*(len(rows)-2)+(True,True)
    label=(None,)*(len(rows)-2)+tuple(cf.annotate(x) for x in items)
    return rows,status,ret,pure,label


def fixture_state(mode):
    net,head,opt,ex,cfg=state(mode);head.reader_policy=SOURCE_READER;cfg['reader_policy']=SOURCE_READER
    ex.counterfactual_weight=.03;cfg['counterfactual_supervision']=profile()
    return net,head,opt,ex,cfg


def pending_plan():
    s=sampler()
    for i in range(1,151):
        p=s.plan(1,i,annotator=annotated,counterfactual_enabled=True)
        if p is None:break
        if p.nll_only==(True,):return s,p
        s.commit(p,p.targets)
    raise AssertionError('No state pair admitted in synthetic fixture')


class CounterfactualTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def test_actual_mirrored_numeric_first_difference_and_strict_labels(self):
        x,y=choices();p,q=cf.annotate(x),cf.annotate(y)
        self.assertEqual(p['pair_id'],q['pair_id']);self.assertEqual((p['row_id'],p['mate_id']),(q['mate_id'],q['row_id']))
        self.assertEqual((p['correct'],p['other']),(q['other'],q['correct']))
        self.assertEqual(p['query']-x.row[1],q['query']-y.row[1])
        plan=cf.prepare_batch([x.row,y.row],(p,q),(True,True));self.assertEqual(plan.total_rows,2)
        for field,value in (('query',p['query']+1),('correct',p['other']),('other',p['correct']),('mate_id',p['row_id']),('alternate',[7374])):
            bad=copy.deepcopy(p);bad[field]=value
            with self.assertRaises(ValueError):cf.prepare_batch([x.row],[bad],(True,))
        with self.assertRaises(ValueError):cf.prepare_batch([x.row],[p],(False,))
        with self.assertRaises(ValueError):cf.prepare_batch([x.row],[None],(True,))
        with self.assertRaises(ValueError):cf.first_difference(x.row,x.row[0][x.row[1]:-2])
        self.assertEqual(cf.prepare_batch([x.row],[None],(False,)).total_rows,0)

    def test_margin_exact_direction_symmetry_extreme(self):
        logits=torch.zeros((1,2),requires_grad=True)
        equal=logits.log_softmax(-1)
        a1=cf.margin_sum(equal,0,1);a2=cf.margin_sum(equal,1,0)
        self.assertEqual(a1.item(),a2.item())
        x=torch.autograd.grad(a1,logits,retain_graph=True)[0];y=torch.autograd.grad(a2,logits)[0]
        torch.testing.assert_close(x,-y,rtol=0,atol=0);self.assertLess(x[0,0].item(),0.);self.assertGreater(x[0,1].item(),0.)
        extreme=torch.tensor([[-1000.,0.]],requires_grad=True)
        loss=cf.margin_sum(extreme,0,1);self.assertEqual(loss.item(),1000.5);loss.backward();self.assertTrue(torch.isfinite(extreme.grad).all())
        with self.assertRaises(ValueError):cf.margin_sum(equal,0,0)

    def test_straddled_pair_plan_cached_proof_and_forged_mate_rejected(self):
        s,first=pending_plan();self.assertTrue(first.nll_only[0]);self.assertEqual(first.annotations,(None,))
        baseline=s.plan(1,s.state['run_steps']+1,annotator=annotated)
        self.assertEqual(first.rows,baseline.rows);self.assertEqual(first.state,baseline.state);self.assertEqual(baseline.counterfactual_annotations,())
        # Replan enabled: verified proof key means no redundant sibling generation.
        first=s.plan(1,s.state['run_steps']+1,annotator=annotated,counterfactual_enabled=True)
        with patch.object(s.state_mixer,'_pair',wraps=s.state_mixer._pair) as observed:
            s.verify_counterfactual_plan(first);observed.assert_not_called()
        p=first.counterfactual_annotations[0];bad=copy.deepcopy(p)
        for n in range(11,200):
            target=base.TOKEN.encode(str(n)).ids
            if len(target)==len(p['alternate']) and target!=p['alternate'] and target!=first.rows[0][0][first.rows[0][1]:-2]:break
        else:raise AssertionError('No alternative numeric fixture')
        bad['alternate']=target;bad['query'],bad['correct'],bad['other']=cf.first_difference(first.rows[0],target)
        fake=dataclasses.replace(first,counterfactual_annotations=(bad,),counterfactual_digest=c.digest((bad,)))
        with self.assertRaisesRegex(ValueError,'deterministic sibling'):s.verify_counterfactual_plan(fake)
        with self.assertRaises(ValueError):s.commit(fake,fake.targets)
        s.verify_counterfactual_plan(first);s.commit(first,first.targets)
        resumed=sampler();resumed.restore(s.snapshot(),s.state['run_steps'],s.state['run_targets'])
        mate=resumed.plan(1,resumed.state['run_steps']+1,annotator=annotated,counterfactual_enabled=True)
        m=mate.counterfactual_annotations[0];self.assertEqual((m['correct'],m['other']),(p['other'],p['correct']))
        self.assertEqual((m['row_id'],m['mate_id']),(p['mate_id'],p['row_id']));self.assertEqual(m['pair_id'],p['pair_id'])
        self.assertEqual(mate,resumed.plan(1,resumed.state['run_steps']+1,annotator=annotated,counterfactual_enabled=True))
        resumed.commit(mate,mate.targets);self.assertIsNone(resumed.state['reasoning']['pending_width'])

    def test_direct_final_mixture_vs_vjp_and_future_independence(self):
        items=choices();rows=[x.row for x in items];labels=tuple(cf.annotate(x) for x in items);pure=(True,True);plan=cf.prepare_batch(rows,labels,pure)
        net,h,_,execution,_=setup('head');h.reader_policy=SOURCE_READER;execution.retrieval_weight=0.;execution.counterfactual_weight=.03
        direct=copy.deepcopy(h);count=sum(len(ids)-start for ids,start in rows);objective=torch.tensor(0.)
        for row,entry in zip(rows,plan.per_row):
            ids,start=row;hidden,tokens=hidden_groups(net,[row],'cpu',execution);hs=hidden[0];ts=tokens[0]
            bank=direct.transitions(hs,ts);pos=torch.arange(start-1,len(ids)-1);target=torch.tensor(ids[start:])
            nll=direct.loss_projected(hs,ts,pos,target,bank,lambda z:base.project(net,z),anchor=0.)/count
            q,correct,other=entry;query=torch.tensor([q]);m,lp,lg,lgen=direct.rows_from_bank(hs,ts,query,bank,log_pointer=True)
            logp=r.log_mixture(base.project(net,m).float().log_softmax(-1),lp,lg,lgen,bank.successors)
            loss=cf.margin_sum(logp,correct,other)*(.03/plan.total_rows);objective=objective+nll+loss
            with torch.no_grad():
                future=hs.clone();future[q+1:]=torch.randn_like(future[q+1:])*1000;ft=ts.clone();ft[q+1:]=15
                b2=direct.transitions(future,ft);v,lp2,lg2,lgen2=direct.rows_from_bank(future,ft,query,b2,log_pointer=True)
                lpnew=r.log_mixture(base.project(net,v).float().log_softmax(-1),lp2,lg2,lgen2,b2.successors)
                torch.testing.assert_close(logp,lpnew,rtol=0,atol=0)
        objective.backward()
        actual=accumulate_step(net,h,rows,'cpu',execution,count,nll_only=pure,counterfactual_plan=plan)
        torch.testing.assert_close(actual,objective.detach(),rtol=2e-6,atol=2e-6)
        for p,q in zip(h.parameters(),direct.parameters()):
            if p.grad is None:self.assertIsNone(q.grad)
            else:torch.testing.assert_close(p.grad,q.grad,rtol=3e-5,atol=3e-6)

    def test_logical_all_aux_gradients_all_modes(self):
        rows,meta,rv,pure,labels=combined();count=sum(len(ids)-s for ids,s in rows)
        ap=a.prepare_batch(rows,meta,'source');rp=g.prepare_batch(rows,rv,2,'source');tp=r.prepare_batch(rows,exclude=pure);cp=cf.prepare_batch(rows,labels,pure)
        self.assertEqual((ap.total_rows,rp.total_groups,tp.total_positions,cp.total_rows),(4,3,16,2))
        for mode in ('head','lora','qlora'):
            net,head,opt,ex,cfg=fixture_state(mode);other,h2=copy.deepcopy(net),copy.deepcopy(head)
            ex2=Execution(peft_train=mode!='head',backbone_mode='grouped',microbatch=2,query_chunk=8,activation_checkpoint=True,retrieval_weight=.05,teacher_weight=.03,status_weight=.03,counterfactual_weight=.03)
            x=accumulate_step(net,head,rows,'cpu',ex,count,retrieval=rp,teacher=tp,status=ap,nll_only=pure,counterfactual_plan=cp)
            y=accumulate_step(other,h2,rows,'cpu',ex2,count,retrieval=rp,teacher=tp,status=ap,nll_only=pure,counterfactual_plan=cp)
            torch.testing.assert_close(x,y,rtol=3e-5,atol=3e-6)
            for p,q in zip((*net.parameters(),*head.parameters()),(*other.parameters(),*h2.parameters())):
                if p.requires_grad:
                    if p.grad is None:self.assertIsNone(q.grad)
                    else:torch.testing.assert_close(p.grad,q.grad,rtol=4e-4,atol=7e-6)
                else:self.assertIsNone(p.grad);self.assertIsNone(q.grad)

    def test_actual_checkpoint_resume_all_modes_and_oom_plan(self):
        rows,meta,rv,pure,labels=combined()
        for mode in ('head','lora','qlora'):
            net,head,opt,ex,cfg=fixture_state(mode);frozen=frozen_copy(net)
            loss,count=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta,nll_only=pure,counterfactual_metadata=labels)
            self.assertTrue(math.isfinite(loss));self.assertEqual(ex.last_counterfactual_rows,2)
            with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_cf_',dir=HOME) as dn:
                path=Path(dn).resolve();save_state(path,head,opt,cfg,1,count,base_model=net)
                nn,nh,no,ne,nc=fixture_state(mode)
                self.assertEqual(load_state(path,nh,optimizer=no,configuration=nc,base_model=nn,allow_fixture=True),(1,count))
                bad=copy.deepcopy(nc);bad['counterfactual_supervision']['weight']=.06
                with self.assertRaises(ValueError):load_state(path,nh,optimizer=no,configuration=bad,base_model=nn,allow_fixture=True)
                x=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta,nll_only=pure,counterfactual_metadata=labels)
                y=optimize_step(nn,nh,no,rows,'cpu',ne,retrieval_metadata=rv,status_metadata=meta,nll_only=pure,counterfactual_metadata=labels)
                self.assertEqual(x,y)
                for p,q in zip((*net.parameters(),*head.parameters()),(*nn.parameters(),*nh.parameters())):torch.testing.assert_close(p,q,rtol=0,atol=0)
                for k,v in frozen.items():self.assertTrue(torch.equal(v,nn.state_dict()[k]),k)
        x,y=choices();rows=[x.row,y.row];labels=tuple(cf.annotate(t) for t in (x,y));pure=(True,True)
        net,head,opt,ex,cfg=fixture_state('head');ex.microbatch=2;calls=[]
        def accumulate(*args,**kw):
            calls.append((kw['counterfactual_plan'],kw['nll_only']))
            for p in head.parameters():p.grad=torch.ones_like(p)
            if len(calls)==1:raise torch.cuda.OutOfMemoryError('synthetic cf retry')
            return head.match.new_tensor(1.)
        with patch.object(engine,'accumulate_step',side_effect=accumulate),patch.object(torch.cuda,'empty_cache'),patch.object(opt,'step',wraps=opt.step) as one:
            optimize_step(net,head,opt,rows,'cuda',ex,retrieval_metadata=(None,None),status_metadata=(None,None),nll_only=pure,counterfactual_metadata=labels)
        self.assertEqual(one.call_count,1);self.assertIs(calls[0][0],calls[1][0]);self.assertIs(calls[0][1],calls[1][1]);self.assertEqual(calls[0][0].total_rows,2)

    def test_actual_counterfactual_cli_train_resume_and_disabled_metadata(self):
        with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_cf_cli_',dir=HOME) as dn:
            path=Path(dn).resolve()/'qa_run';source=[{'ids':ids,'resp_start':start} for ids,start in real_fixture()]
            def prepared(root,split):self.assertEqual(split,'train');return source,base.TRAIN_SHA
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):kw['fixture']=True;return sampler_cls(*args,**kw)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=['nexus.train','--run','fixture','--device','cpu','--curriculum','grounded-v4','--copy-policy','source','--reader-policy',SOURCE_READER,'--context','384','--batch','3','--max-steps','10','--microbatch','1','--threads','2','--backbone-mode','grouped','--hidden-cache-mib','0','--retrieval-aux','.05','--teacher-kl','.03','--status-aux','.03','--counterfactual-aux','.03']
            def run_cli(resume=False):
                seen=[]
                def step(*args,**kw):
                    result=optimize_step(*args,**kw);ex=args[5]
                    self.assertEqual(ex.last_counterfactual_rows,ex.last_nll_only_rows)
                    seen.append(ex.last_counterfactual_rows);return result
                with ExitStack() as stack:
                    for p in (patch('sys.argv',args),patch.object(train,'directory',return_value=path),patch.object(train,'prepared',side_effect=prepared),patch.object(c,'Sampler',side_effect=fixture_sampler),patch.object(train,'NexusHead',side_effect=fixture_head),patch.object(base,'load_for',side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()),patch.object(train,'optimize_step',side_effect=step)):stack.enter_context(p)
                    if resume:
                        stack.enter_context(patch.object(train,'adapter_info',side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]))
                        stack.enter_context(patch.object(train,'read_checkpoint',side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)))
                    train.main()
                return sum(seen)
            observed=run_cli();info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck['step'],10);self.assertGreater(observed,0);self.assertEqual(observed,ck['sampler']['reasoning']['next'])
            self.assertEqual(ck['training']['counterfactual_supervision'],profile())
            args[args.index('--max-steps')+1]='11';args.append('--resume');extra=run_cli(True)
            info2,ck2=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck2['step'],11);self.assertEqual(ck2['sampler']['reasoning']['next'],observed+extra)
            args[args.index('--counterfactual-aux')+1]='0';args[args.index('--max-steps')+1]='12'
            with self.assertRaisesRegex(ValueError,'Resume config differs'):run_cli(True)
            self.assertEqual(read_checkpoint(path,allow_fixture=True)[0],info2)
        # λ0 ignores even deliberately malformed unused metadata, with state
        # NLL mask still active and all other objective behavior equal.
        rows,meta,rv,pure,labels=combined();n,h,o,e,_=fixture_state('head');e.counterfactual_weight=0.
        nn,nh,no,ne,_=fixture_state('head');ne.counterfactual_weight=0.
        x=optimize_step(n,h,o,rows,'cpu',e,retrieval_metadata=rv,status_metadata=meta,nll_only=pure)
        y=optimize_step(nn,nh,no,rows,'cpu',ne,retrieval_metadata=rv,status_metadata=meta,nll_only=pure,counterfactual_metadata={'poison':'ignored'})
        self.assertEqual(x,y)
        for p,q in zip((*n.parameters(),*h.parameters()),(*nn.parameters(),*nh.parameters())):torch.testing.assert_close(p,q,rtol=0,atol=0)

    def test_n9_v4_alias_only_exact_data_and_zero_cf(self):
        s=sampler();prior=copy.deepcopy(s.manifest);prior['generator_sha']=c.N9_GENERATOR_SHA;prior['state_mixer_sha']=c.N9_MIXER_SHA;prior['sha256']=c.digest({k:v for k,v in prior.items() if k!='sha256'})
        s.adopt_compatible_manifest(prior);self.assertEqual(s.manifest,prior)
        bad=copy.deepcopy(prior);bad['state_mixer_sha']='0'*64;bad['sha256']=c.digest({k:v for k,v in bad.items() if k!='sha256'})
        with self.assertRaises(ValueError):sampler().adopt_compatible_manifest(bad)
        _,_,_,_,cfg=fixture_state('head');del cfg['counterfactual_supervision'];cfg['curriculum']=s.manifest
        old=copy.deepcopy(cfg)
        for key,digest in train.N9_AUX_SHA.items():old[key]['implementation_sha']=digest
        new=copy.deepcopy(cfg);train.adopt_n6_aux(new,old);self.assertEqual(new,old)
        train.retrieval_contract(new,for_save=True);train.teacher_contract(new,for_save=True);train.status_contract(new,for_save=True)
        new=copy.deepcopy(cfg);new['counterfactual_supervision']=profile();train.adopt_n6_aux(new,old)
        for key in train.N9_AUX_SHA:self.assertNotEqual(new[key],old[key])

if __name__=='__main__':unittest.main(verbosity=2)
