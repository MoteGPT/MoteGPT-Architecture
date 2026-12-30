"""Neutral paired v3 status diagnostic functional tests (not a benchmark)."""
import copy,json,math,tempfile,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
from . import answerability as a,curriculum as c,grounding as g,retention as r,base,peft,engine,train,chat
from .fixture import Tiny,frozen_copy
from .head import NexusHead,Config,DecodeMemory
from .engine import Execution,accumulate_step,optimize_step
from .test_grounding_loss import setup
from .test_retention import profile as teacher_profile
from .test_curriculum import real_fixture
from .train import HOME,save_state,load_state,read_checkpoint


def data():
    rows=[];status=[];retrieval=[]
    for i in (0,1,2,4,9):
        record,row=c.make_record(614,i,256,recipe=c.V3_RECIPE)
        rows.append(row);status.append(a.annotate(record,row));retrieval.append(g.annotate(record,row))
    p=base.prompt("Ordinary replay fixture")
    rows.append((p+[4,5,6]*7+[7376,30001],len(p)));status.append(None);retrieval.append(None)
    return rows,tuple(status),tuple(retrieval)


def status_profile(weight=.03):
    return dict(profile=a.PROFILE,weight=weight,implementation_sha=a.implementation_sha(),classes=list(a.CLASSES),scope="paired-grounded-v3",diagnostic_only=True)


def state(mode):
    net,old,_,execution,cfg=setup(mode)
    head=NexusHead(old.cfg,copy_policy="source",answerability=True)
    missing=head.load_state_dict(old.state_dict(),strict=False)
    assert set(missing.missing_keys)=={"answerability.weight","answerability.bias"}
    with torch.no_grad():head.answerability.weight.normal_(std=.03)
    opt=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
    execution.status_weight=.03;execution.teacher_weight=.03
    cfg["answerability_supervision"]=status_profile();cfg["teacher_retention"]=teacher_profile(mode)
    return net,head,opt,execution,cfg


class AnswerabilityTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(614)

    def test_v3_pairs_no_prompt_or_version_support_shortcut(self):
        changed_versions=set();labels=set();ordering=set()
        for seed in (0,614,2718,20261224,7):
            for width in (256,384,1024,3072):
                for i,j in ((0,1),(6,7),(4,9)):
                    x,rx=c.make_record(seed,i,width,recipe=c.V3_RECIPE);y,ry=c.make_record(seed,j,width,recipe=c.V3_RECIPE)
                    self.assertEqual(x['question'],y['question']);self.assertEqual(rx[1],ry[1]);self.assertEqual(x['scenario_id'],y['scenario_id'])
                    self.assertEqual([d['doc_id'] for d in x['docs']],[d['doc_id'] for d in y['docs']])
                    xx=c.parse_docs(x['docs'],x['lang'],x['family']);yy=c.parse_docs(y['docs'],y['lang'],y['family'])
                    diffs=[]
                    for p,q in zip(xx,yy):
                        for k in p[2].groupdict():
                            if p[2][k]!=q[2][k]:diffs.append((k,p[2][k],q[2][k]))
                        self.assertTrue(all(1<=int(t[2]['version'])<=8 for t in (p,q) if t[1]=='code'))
                    self.assertEqual(len(diffs),1);self.assertEqual(diffs[0][0], 'version' if j==9 else 'entity')
                    if j==9:
                        changed_versions.add(int(diffs[0][1])>int(diffs[0][2]));ordering.add(x['docs'].index(next(d for d in x['docs'] if d['text'] not in [f['text'] for f in y['docs']]))==0)
                    self.assertEqual((a.annotate(x,rx)['label'],a.annotate(y,ry)['label']),(0,2 if j==9 else 1))
                    labels.add(a.annotate(y,ry)['label'])
        self.assertEqual(changed_versions,{False,True});self.assertEqual(labels,{1,2})
        rec,row=c.make_record(614,0,256);bad=copy.deepcopy(rec);bad['schema']=c.V3_SCHEMA;bad['record_id']=c.digest({k:v for k,v in bad.items() if k!='record_id'})
        with self.assertRaises(ValueError):c.validate(bad)
        with self.assertRaises(ValueError):a.annotate(rec,row)
        src=real_fixture();s=c.Sampler(src,'fixture',256,614,fixture=True);v=c.Sampler(src,'fixture',256,614,fixture=True,recipe=c.V3_RECIPE)
        for old,new in ((s,v),(v,s)):
            with self.assertRaises(ValueError):new.adopt_compatible_manifest(old.manifest)
            with self.assertRaises(ValueError):new.inherit(old.manifest,old.state,0,0)

    def test_status_labels_loss_only_and_future_invariant(self):
        rows,meta,_=data();plan=a.prepare_batch(rows,meta,'source')
        self.assertEqual(plan.class_counts,(2,1,1));self.assertEqual(plan.total_rows,4)
        self.assertIsNone(meta[2]);self.assertIsNone(meta[-1])
        bad=copy.deepcopy(meta);bad[0]['query']+=1
        with self.assertRaises(ValueError):a.prepare_batch(rows,bad,'source')
        rec,row=c.make_record(614,0,256,recipe=c.V3_RECIPE)
        with self.assertRaises(ValueError):a.annotate(rec,(row[0][:row[1]]+[7,8,7376,30001],row[1]))
        h=NexusHead(Config(width=24,heads=2,head_dim=8),copy_policy='source',answerability=True)
        with torch.no_grad():h.answerability.weight.normal_(std=.1)
        ids,start=row;tokens=torch.tensor(ids[:-1]);hidden=torch.randn(len(tokens),24,requires_grad=True)
        pos=torch.tensor([start-1]);before=h.status_from_bank(hidden,tokens,pos,h.transitions(hidden,tokens))
        future=hidden.detach().clone();future[start:]=torch.randn_like(future[start:])*1000
        ft=tokens.clone();ft[start:]=15
        after=h.status_from_bank(future,ft,pos,h.transitions(future,ft))
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        torch.nn.functional.cross_entropy(before,torch.tensor([2])).backward()
        self.assertTrue(torch.equal(hidden.grad[start:],torch.zeros_like(hidden.grad[start:])))
        self.assertTrue(torch.isfinite(hidden.grad).all())
        self.assertEqual(sum(p.numel() for p in h.answerability.parameters()),87)
        for ptr,mask in ((torch.zeros(1,0),torch.zeros(1,0,dtype=torch.bool)),(torch.ones(1,1),torch.ones(1,1,dtype=torch.bool)),(torch.zeros(1,8),torch.zeros(1,8,dtype=torch.bool))):
            self.assertTrue(torch.isfinite(h.status_logits(torch.randn(1,24),ptr,mask)).all())

    def test_uniform_certainty_no_length_feature_and_fabricated_scope(self):
        head=NexusHead(Config(width=24,heads=2,head_dim=8),copy_policy='source',answerability=True)
        captured=[]
        handle=head.answerability.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
        try:
            for n in (1,2,10,100,1024):
                head.status_logits(torch.ones(1,24),torch.full((1,n),1./n),torch.ones((1,n),dtype=torch.bool))
        finally:handle.remove()
        for features in captured:
            torch.testing.assert_close(features[0,-4:],torch.tensor([1.,0.,0.,0.]),rtol=0,atol=2e-6)
        for i in (2,3,8):
            record,row=c.make_record(614,i,384,recipe=c.V3_RECIPE)
            self.assertIsNone(a.annotate(record,row))
            forged=dict(schema=a.PROFILE,row_sha=c.digest(row),query=row[1]-1,task=record['task'],label=0,scenario=record['scenario_id'],record_id=record['record_id'])
            with self.assertRaises(ValueError):a.prepare_batch([row],[forged],'source')

    def test_status_only_whitelist_rejects_moving_base(self):
        rows,meta,_=data();net,head,opt,ex,cfg=state('lora')
        ex.retrieval_weight=ex.teacher_weight=0.
        net.base.embed.weight.requires_grad_(True)
        bad=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
        with self.assertRaisesRegex(ValueError,'unfrozen non-LoRA'):optimize_step(net,head,bad,rows,'cpu',ex,status_metadata=meta)
        self.assertEqual(len(bad.state),0);net.base.embed.weight.requires_grad_(False)
        foreign=torch.nn.Parameter(torch.zeros(1))
        bad=torch.optim.AdamW(list(head.parameters())+peft.trainable(net)+[foreign],lr=.001)
        with self.assertRaisesRegex(ValueError,'non-adapter parameter'):optimize_step(net,head,bad,rows,'cpu',ex,status_metadata=meta)
        self.assertEqual(len(bad.state),0)

    def test_logical_aux_denominators_all_modes(self):
        rows,meta,rv=data();target=sum(len(ids)-s for ids,s in rows)
        ap=a.prepare_batch(rows,meta,'source');rp=g.prepare_batch(rows,rv,2,'source');tp=r.prepare_batch(rows)
        self.assertEqual((ap.total_rows,rp.total_groups,tp.total_positions),(4,3,16))
        for mode in ('head','lora','qlora'):
            net,head,opt,ex,cfg=state(mode);other,h2=copy.deepcopy(net),copy.deepcopy(head)
            ex2=Execution(peft_train=mode!='head',backbone_mode='grouped',microbatch=2,query_chunk=8,activation_checkpoint=True,retrieval_weight=.05,teacher_weight=.03,status_weight=.03)
            x=accumulate_step(net,head,rows,'cpu',ex,target,retrieval=rp,teacher=tp,status=ap)
            y=accumulate_step(other,h2,rows,'cpu',ex2,target,retrieval=rp,teacher=tp,status=ap)
            torch.testing.assert_close(x,y,rtol=3e-5,atol=3e-6)
            for p,q in zip((*net.parameters(),*head.parameters()),(*other.parameters(),*h2.parameters())):
                if p.requires_grad:
                    if p.grad is None:self.assertIsNone(q.grad)
                    else:torch.testing.assert_close(p.grad,q.grad,rtol=4e-4,atol=7e-6)
                else:self.assertIsNone(p.grad);self.assertIsNone(q.grad)

    def test_actual_status_checkpoint_resume_all_modes(self):
        rows,meta,rv=data()
        for mode in ('head','lora','qlora'):
            net,head,opt,ex,cfg=state(mode);frozen=frozen_copy(net)
            loss,count=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta)
            self.assertTrue(math.isfinite(loss));self.assertEqual(ex.last_status_classes,(2,1,1))
            with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_status_',dir=HOME) as dn:
                path=Path(dn).resolve();save_state(path,head,opt,cfg,1,count,base_model=net)
                nn,nh,no,ne,nc=state(mode)
                self.assertEqual(load_state(path,nh,optimizer=no,configuration=nc,base_model=nn,allow_fixture=True),(1,count))
                bad=copy.deepcopy(nc);bad['answerability_supervision']['weight']=.06
                with self.assertRaises(ValueError):load_state(path,nh,optimizer=no,configuration=bad,base_model=nn,allow_fixture=True)
                x=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta)
                y=optimize_step(nn,nh,no,rows,'cpu',ne,retrieval_metadata=rv,status_metadata=meta)
                self.assertEqual(x,y)
                for p,q in zip((*net.parameters(),*head.parameters()),(*nn.parameters(),*nh.parameters())):torch.testing.assert_close(p,q,rtol=0,atol=0)
                for k,v in frozen.items():self.assertTrue(torch.equal(v,nn.state_dict()[k]),k)

    def test_status_oom_retry_uses_identical_logical_plans(self):
        rows,meta,rv=data();net,head,opt,ex,cfg=state('head');ex.microbatch=2;calls=[]
        def accumulate(*args,**kw):
            calls.append((kw['retrieval'],kw['teacher'],kw['status']))
            for p in head.parameters():p.grad=torch.ones_like(p)
            if len(calls)==1:raise torch.cuda.OutOfMemoryError('synthetic status retry')
            return head.match.new_tensor(1.)
        with patch.object(engine,'accumulate_step',side_effect=accumulate),patch.object(torch.cuda,'empty_cache'),patch.object(opt,'step',wraps=opt.step) as step:
            optimize_step(net,head,opt,rows,'cuda',ex,retrieval_metadata=rv,status_metadata=meta)
        self.assertEqual(step.call_count,1);self.assertEqual(len(calls),2)
        for p,q in zip(calls[0],calls[1]):self.assertIs(p,q)
        self.assertEqual(calls[0][2].class_counts,(2,1,1));self.assertEqual(ex.microbatch,1)

    def test_status_warm_start_only_explicit_new_head(self):
        net,h,opt,ex,cfg=setup('head')
        with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_status_warm_',dir=HOME) as dn:
            path=Path(dn).resolve();save_state(path,h,opt,cfg,1,3,base_model=net)
            info,ck=read_checkpoint(path,allow_fixture=True)
            target=NexusHead(h.cfg,copy_policy='source',answerability=True)
            with self.assertRaisesRegex(ValueError,'Status head differs'):train.apply_checkpoint(ck,target,base_model=net,allow_fixture=True)
            train.apply_checkpoint(ck,target,base_model=net,allow_fixture=True,allow_new_status=True)
            for key,old in h.state_dict().items():torch.testing.assert_close(target.state_dict()[key],old,rtol=0,atol=0)
            self.assertTrue(all(v.abs().sum().item()==0 for v in target.answerability.parameters()))
            bad=copy.deepcopy(ck);bad['adapter']['unexpected']=torch.ones(1)
            with self.assertRaises(ValueError):train.apply_checkpoint(bad,target,base_model=net,allow_fixture=True,allow_new_status=True)

    def test_request_diagnostic_never_changes_token_selection(self):
        net,h,_,_,_=state('head');net.eval();h.eval()
        p=base.prompt('Which code?','Code=green.');reports=[]
        plain=list(chat.generate(net,h,p,3,force_chunked=True,window=16,overlap=4))
        with_report=list(chat.generate(net,h,p,3,force_chunked=True,window=16,overlap=4,status_callback=reports.append))
        self.assertEqual(plain,with_report);self.assertEqual(len(reports),1);self.assertEqual(set(reports[0]),set(a.CLASSES));self.assertAlmostEqual(sum(reports[0].values()),1.,places=6)
        reports=[];list(chat.generate(net,h,base.prompt('Ordinary instruction'),2,status_callback=reports.append));self.assertEqual(reports,[None])
        # Finite diagnostic parameters may still overflow their output; this
        # optional side report cannot abort otherwise valid generation.
        with torch.no_grad():
            h.answerability.weight.zero_();h.answerability.weight[:,h.cfg.width]=torch.finfo(torch.float32).max
            h.answerability.bias.fill_(torch.finfo(torch.float32).max)
        reports=[];plain=list(chat.generate(net,h,p,3));diagnosed=list(chat.generate(net,h,p,3,status_callback=reports.append))
        self.assertEqual(plain,diagnosed);self.assertEqual(reports,[{'error':'non-finite diagnostic'}])
        with torch.no_grad():h.answerability.weight.zero_();h.answerability.bias.zero_()
        tokens=torch.tensor(p);hidden=torch.randn(len(tokens),24)
        for compact in (False,True):
            bank=DecodeMemory(h,hidden,tokens,len(tokens)+3,compact=compact)
            expected=h.status_from_bank(hidden,tokens,torch.tensor([len(tokens)-1]),h.transitions(hidden,tokens))
            torch.testing.assert_close(bank.source_status(),expected,rtol=1e-5,atol=1e-6)
            bank.append(torch.randn(1,24),4)
            with self.assertRaises(ValueError):bank.source_status()

    def test_actual_v3_cli_train_resume_all_aux(self):
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_v3_cli_",dir=HOME) as dn:
            path=Path(dn).resolve()/"qa_run"
            source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
            def prepared(root,split):self.assertEqual(split,"train");return source,base.TRAIN_SHA
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):return sampler_cls(*args,**kw,fixture=True)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=["nexus.train","--run","fixture","--device","cpu","--curriculum","grounded-v3",
                  "--copy-policy","source","--context","256","--batch","3","--max-steps","1",
                  "--microbatch","1","--threads","2","--backbone-mode","grouped","--hidden-cache-mib","0",
                  "--retrieval-aux",".05","--teacher-kl",".03","--status-aux",".03"]
            def run_cli(resume=False):
                with ExitStack() as stack:
                    for p in (patch("sys.argv",args),patch.object(train,"directory",return_value=path),
                        patch.object(train,"prepared",side_effect=prepared),patch.object(c,"Sampler",side_effect=fixture_sampler),
                        patch.object(train,"NexusHead",side_effect=fixture_head),patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval())):
                        stack.enter_context(p)
                    if resume:
                        stack.enter_context(patch.object(train,"adapter_info",side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]))
                        stack.enter_context(patch.object(train,"read_checkpoint",side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)))
                    optimize=stack.enter_context(patch.object(train,"optimize_step",wraps=optimize_step));train.main()
                    return optimize.call_args.args[5]
            ex=run_cli();self.assertGreater(ex.last_status_rows,0);self.assertGreater(ex.last_retrieval_groups,0);self.assertGreater(ex.last_teacher_positions,0)
            info,ck=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck['step'],1)
            self.assertEqual(ck['training']['curriculum']['recipe'],c.V3_RECIPE);self.assertEqual(ck['training']['answerability_supervision'],status_profile())
            self.assertIn('answerability.weight',ck['adapter'])
            args[args.index('--max-steps')+1]='2';args.append('--resume');run_cli(True)
            info,ck=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck['step'],2)
            args[args.index('--status-aux')+1]='.04';args[args.index('--max-steps')+1]='3'
            with self.assertRaisesRegex(ValueError,'Resume config differs'):run_cli(True)
            self.assertEqual(read_checkpoint(path,allow_fixture=True)[0],info)
            with self.assertRaises(ValueError):read_checkpoint(path)

    def test_n6_exact_implementation_alias_is_narrow(self):
        _,_,_,_,cfg=setup('head');cfg['teacher_retention']=teacher_profile('head')
        old=copy.deepcopy(cfg)
        for key,digest in train.N6_AUX_SHA.items():old[key]['implementation_sha']=digest
        new=copy.deepcopy(cfg);train.adopt_n6_aux(new,old);self.assertEqual(new,old)
        train.retrieval_contract(new,for_save=True);train.teacher_contract(new,for_save=True)
        changed=copy.deepcopy(old);changed['teacher_retention']['weight']=.07
        new=copy.deepcopy(cfg);train.adopt_n6_aux(new,changed);self.assertNotEqual(new['teacher_retention'],changed['teacher_retention'])
        new=copy.deepcopy(cfg);new['answerability_supervision']=status_profile();train.adopt_n6_aux(new,old)
        self.assertNotEqual(new['retrieval_supervision'],old['retrieval_supervision'])

if __name__=='__main__':unittest.main(verbosity=2)
