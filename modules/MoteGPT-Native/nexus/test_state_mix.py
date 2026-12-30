"""V4 strict chronology state mix sampler contracts, no model quality benchmark."""
import copy,json,tempfile,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
from . import state_mix as sm,curriculum as c,base,grounding as g,answerability as a,retention as r,engine,train
from .fixture import Tiny
from .head import NexusHead,Config,SOURCE_READER
from .test_answerability import state
from .train import HOME,read_checkpoint


def real_fixture(count=24):
    out=[]
    for i in range(count):
        p=base.prompt('Natural replay '+('word '*80)+str(i))
        out.append((p+[4]*(12+i%4)+[7376,30001],len(p)))
    return out


def sampler(width=384,recipe=c.V4_RECIPE):
    return c.Sampler(real_fixture(), 'DO_NOT_USE_fixture',width,614,fixture=True,recipe=recipe)


def annotated(record,row):
    # Reasoning examples must never invoke this grounded oracle annotation.
    if record['schema']!=c.V3_SCHEMA:raise AssertionError('State row entered grounded auxiliary annotator')
    return dict(retrieval=g.annotate(record,row),status=a.annotate(record,row))


def pending_sampler():
    s=sampler()
    for step in range(1,151):
        p=s.plan(1,step,annotator=annotated)
        if p is None:break
        s.commit(p,p.targets)
        if s.state['reasoning']['pending_width'] is not None:return s
    raise AssertionError('State pair never admitted on fixture')


class StateMixTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2);torch.manual_seed(614)

    def test_pair_reservation_deferral_resume_and_exact_counters(self):
        mix=sm.StateMixer(614,384);s=sm.initial();initial=copy.deepcopy(s)
        self.assertIsNone(mix.choose(s,1));self.assertEqual(s,initial)
        self.assertIsNotNone(mix.cache)
        p=mix.choose(s,10000);q=mix.choose(s,10000);self.assertEqual(p,q);self.assertEqual(s,initial)
        # Returned rows/receipts are copies; cannot poison cached replay.
        p.row[0][0]=42;p.receipt['world_ids'][0]='0'*64
        p=mix.choose(s,10000);self.assertEqual(p,q)
        mix.accept(s,p);self.assertEqual(s['next'],1);self.assertEqual(s['pending_width'],384)
        sm.validate(s,384,10000)
        future=sm.StateMixer(614,512);mate=future.choose(s,10000)
        self.assertEqual(mate.variant,1);self.assertEqual(mate.receipt,p.receipt);self.assertNotEqual(mate.row_id,p.row_id)
        future.accept(s,mate);sm.validate(s,512,10000)
        self.assertEqual(s['next'],2);self.assertIsNone(s['pending_width']);self.assertEqual(s['numeric_targets'],s['targets']-4)
        self.assertEqual(s['prompt_tokens'],2*p.receipt['prompt']);self.assertEqual(s['locale_counts'],{'en':2,'ru':0})
        for key in ('targets','prompt_tokens','numeric_targets','next_candidate'):
            bad=copy.deepcopy(s);bad[key]+=1
            with self.assertRaises(ValueError):sm.validate(bad,512,10000)
        with self.assertRaises(ValueError):sm.validate(s,512,1)
        gap=copy.deepcopy(s);gap['pairs'][0]['index']=5000;gap['next_candidate']=5001
        with self.assertRaises(ValueError):sm.validate(gap,512,10000)
        forged=copy.deepcopy(s);forged['pairs'][0]['world_ids'][0]='0'*64
        sm.validate(forged,512,10000) # shape alone is not semantic proof
        with self.assertRaisesRegex(ValueError,'deterministic generation'):future.verify_receipts(forged)

    def test_duplicate_pair_world_rows_bounded_skip_and_no_cursor_mutation(self):
        mix=sm.StateMixer(614,384);s=sm.initial();p=mix.choose(s,10000);mix.accept(s,p);mix.accept(s,mix.choose(s,10000))
        first=copy.deepcopy(s);receipt,rows=mix._pair(2,384,'ru')
        self.assertNotEqual(receipt['pair_id'],s['pairs'][0]['pair_id'])
        duplicate=copy.deepcopy(receipt);duplicate['world_ids'][0]=s['pairs'][0]['world_ids'][0];duplicate['index']=1
        def pair(index,width,locale):return (duplicate,rows) if index==1 else (receipt,rows)
        with patch.object(mix,'_pair',side_effect=pair):
            selected=mix.choose(s,10000)
        self.assertEqual(selected.receipt['index'],2);self.assertEqual(s,first)
        with patch.object(mix,'_pair',return_value=(duplicate,rows)):
            with self.assertRaisesRegex(ValueError,'duplicate search exhausted'):mix.choose(s,10000)
        self.assertEqual(s,first)
        mix.accept(s,selected);self.assertEqual(s['next_candidate'],3)
        bad=copy.deepcopy(s);bad['pairs'][-1]['world_ids'][0]=bad['pairs'][0]['world_ids'][0]
        with self.assertRaisesRegex(ValueError,'Duplicate'):sm.validate(bad,384,10000)
        # Normalized semantic ID is invariant to synonyms/side mirroring.
        from nexus_state.scenarios import Event,World
        a1=World((48,36),(Event('new',0,4),Event('half',0,None)),1)
        a2=World((36,48),(Event('audit+',1,4),Event('half',1,None)),0)
        self.assertEqual(sm.world_digest(a1),sm.world_digest(a2))

    def test_actual_mixed_plan_exact_pair_scope_and_cap(self):
        s=sampler();seen=[];state_rows=[]
        for step in range(1,100):
            p=s.plan(3,step,annotator=annotated)
            if p is None:break
            self.assertEqual(p,s.plan(3,step,annotator=annotated))
            reserved={rid for pair in p.state['reasoning']['pairs'] for rid in pair['row_ids']}
            from nexus_state.rows import row_digest
            for row,meta,pure in zip(p.rows,p.annotations,p.nll_only):
                rid=row_digest(*row)
                if rid in reserved:
                    self.assertTrue(pure);self.assertIsNone(meta);self.assertEqual(r.prepare_batch([row]).total_positions,0)
                    self.assertEqual(row[0][1],30002);state_rows.append(rid)
                else:
                    self.assertFalse(pure)
                    if meta is not None:self.assertEqual(set(meta),{'retrieval','status'})
            s.commit(p,p.targets)
            rs=s.state['reasoning'];self.assertTrue(sm.prompt_cap_ok(rs,s.state['real_prompt_tokens']+s.state['synthetic_prompt_tokens']))
            if rs['next']>=4:break
        self.assertGreaterEqual(rs['next'],4);self.assertEqual(len(state_rows),rs['next']);self.assertEqual(len(set(state_rows)),len(state_rows))
        self.assertEqual(rs['numeric_targets'],rs['targets']-2*rs['next']);self.assertEqual(rs['locale_counts'],{'en':2,'ru':2})
        self.assertIn('desired 5%',s.summary());self.assertIn('cap 15%',s.summary())
        self.assertEqual(s.manifest['state_recipe'],sm.STATE_RECIPE);self.assertEqual(s.manifest['state_module_sha'],sm.LAB_MODULE_SHA)
        v3=sampler(recipe=c.V3_RECIPE)
        with self.assertRaises(ValueError):v3.adopt_compatible_manifest(s.manifest)
        with self.assertRaises(ValueError):v3.inherit(s.manifest,s.state,s.state['run_steps'],s.state['run_targets'])
        with self.assertRaises(ValueError):sampler().adopt_compatible_manifest(v3.manifest)

    def test_pending_pair_warm_start_and_oom_transaction(self):
        first=pending_sampler();old=first.snapshot();reason=old['reasoning'];self.assertEqual(reason['next']%2,1)
        nextstage=sampler(width=512);nextstage.inherit(first.manifest,old,old['run_steps'],old['run_targets'])
        self.assertEqual(nextstage.state['reasoning']['pending_width'],384)
        p=nextstage.plan(1,1,annotator=annotated);q=nextstage.plan(1,1,annotator=annotated);self.assertEqual(p,q)
        self.assertEqual(p.annotations,(None,));self.assertEqual(p.nll_only,(True,));self.assertEqual(p.state['reasoning']['next'],reason['next']+1)
        self.assertIsNone(p.state['reasoning']['pending_width']);self.assertEqual(p.state['used_real'],old['used_real'])
        from nexus_state.rows import row_digest
        self.assertEqual(row_digest(*p.rows[0]),reason['pairs'][-1]['row_ids'][1])
        net,head,opt,ex,cfg=state('head');ex.microbatch=2;calls=[]
        def accumulate(*args,**kw):
            calls.append((args[2],kw['nll_only']));self.assertEqual(kw,{'nll_only':(True,)})
            for x in head.parameters():x.grad=torch.ones_like(x)
            if len(calls)==1:raise torch.cuda.OutOfMemoryError('synthetic state pair retry')
            return head.match.new_tensor(1.)
        with patch.object(engine,'accumulate_step',side_effect=accumulate),patch.object(torch.cuda,'empty_cache'),patch.object(opt,'step',wraps=opt.step) as one:
            loss,targets=engine.optimize_step(net,head,opt,p.rows,'cuda',ex,retrieval_metadata=(None,),status_metadata=(None,),nll_only=p.nll_only)
        self.assertEqual(one.call_count,1);self.assertIs(calls[0][0],calls[1][0]);self.assertIs(calls[0][1],calls[1][1]);self.assertEqual((ex.last_retrieval_groups,ex.last_teacher_positions,ex.last_status_rows,ex.last_nll_only_rows),(0,0,0,1))
        self.assertEqual(nextstage.state['reasoning'],reason)
        nextstage.commit(p,targets);self.assertEqual(nextstage.state['reasoning']['next'],reason['next']+1)
        with self.assertRaises(ValueError):nextstage.commit(p,targets)

    def test_external_receipts_replayed_only_at_restore_and_mask_identity(self):
        first=pending_sampler();old=first.snapshot();p=first.plan(1,old['run_steps']+1,annotator=annotated)
        with patch.object(first.state_mixer,'verify_receipts',wraps=first.state_mixer.verify_receipts) as verify:
            first.commit(p,p.targets);verify.assert_not_called()
        s=first.snapshot();resumed=sampler()
        with patch.object(resumed.state_mixer,'verify_receipts',wraps=resumed.state_mixer.verify_receipts) as verify:
            resumed.restore(s,s['run_steps'],s['run_targets']);verify.assert_called_once()
        self.assertEqual(resumed.snapshot(),s)
        forged=copy.deepcopy(s);forged['reasoning']['pairs'][0]['world_ids'][0]='0'*64
        with self.assertRaisesRegex(ValueError,'deterministic generation'):resumed.restore(forged,s['run_steps'],s['run_targets'])
        self.assertEqual(resumed.snapshot(),s)
        with self.assertRaisesRegex(RuntimeError,'Stopped during'):resumed.restore(s,s['run_steps'],s['run_targets'],stop=lambda:True)
        self.assertEqual(resumed.snapshot(),s)
        # Valid digest but wrong objective row flag must fail at commit.
        first=pending_sampler();p=first.plan(1,first.state['run_steps']+1,annotator=annotated)
        import dataclasses
        bad=dataclasses.replace(p,nll_only=(False,),nll_only_digest=c.digest((False,)))
        with self.assertRaisesRegex(ValueError,'objective rows'):first.commit(bad,bad.targets)

    def test_state_strict_nll_even_teacher_off_and_aux_exclusion(self):
        from .test_grounding_loss import setup
        from .engine import accumulate_step,hidden_groups,Execution
        row=sm.smoke_row(614,384);count=len(row[0])-row[1]
        net,h,_,execution,_=setup('head');execution.retrieval_weight=execution.teacher_weight=0.
        direct=copy.deepcopy(h);hids,tokens=hidden_groups(net,[row],'cpu',execution);hs=hids[0,:len(row[0])-1];ts=tokens[0,:len(row[0])-1]
        pos=torch.arange(row[1]-1,len(row[0])-1);labels=torch.tensor(row[0][row[1]:])
        ref=direct.loss_projected(hs,ts,pos,labels,direct.transitions(hs,ts),lambda z:base.project(net,z),anchor=0.)/count
        ref.backward()
        loss=accumulate_step(net,h,[row],'cpu',execution,count,nll_only=(True,))
        torch.testing.assert_close(loss,ref.detach(),rtol=2e-6,atol=2e-6)
        for p,q in zip(h.parameters(),direct.parameters()):
            if p.grad is None:self.assertIsNone(q.grad)
            else:torch.testing.assert_close(p.grad,q.grad,rtol=2e-5,atol=2e-6)
        # Even a direct no-context row explicitly marked pure cannot receive
        # teacher positions or auxiliary metadata, not just ordinary scope.
        p=base.prompt('Ordinary replay');general=(p+[4,5,7376,30001],len(p))
        self.assertGreater(r.prepare_batch([general]).total_positions,0)
        self.assertEqual(r.prepare_batch([general],exclude=(True,)).total_positions,0)
        opt=torch.optim.AdamW(h.parameters(),lr=.001)
        with self.assertRaisesRegex(ValueError,'NLL-only state row'):
            engine.optimize_step(net,h,opt,[row],'cpu',execution,nll_only=(True,),retrieval_metadata=({'forged':True},))
        self.assertEqual(len(opt.state),0)

    def test_historical_v2_v3_manifest_alias_and_recipe_isolation(self):
        for recipe in (c.RECIPE,c.V3_RECIPE):
            s=sampler(recipe=recipe);prior=copy.deepcopy(s.manifest);prior['generator_sha']=c.N7_N8_GENERATOR_SHA;prior['sha256']=c.digest({k:v for k,v in prior.items() if k!='sha256'})
            s.adopt_compatible_manifest(prior);self.assertNotIn('reasoning',s.state)
            self.assertNotIn('state_recipe',s.manifest)
        v4=sampler();old=copy.deepcopy(v4.manifest);old['generator_sha']=c.N7_N8_GENERATOR_SHA;old['sha256']=c.digest({k:v for k,v in old.items() if k!='sha256'})
        with self.assertRaises(ValueError):v4.adopt_compatible_manifest(old)
        self.assertEqual(v4.state['schema'],'nexus-sampler-state-v4')

    def test_actual_v4_cli_train_resume_and_no_cross_recipe(self):
        with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_v4_cli_',dir=HOME) as dn:
            path=Path(dn).resolve()/'qa_run';source=[{'ids':ids,'resp_start':start} for ids,start in real_fixture()]
            def prepared(root,split):self.assertEqual(split,'train');return source,base.TRAIN_SHA
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):kw['fixture']=True;return sampler_cls(*args,**kw)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=['nexus.train','--run','fixture','--device','cpu','--curriculum','grounded-v4','--copy-policy','source','--reader-policy',SOURCE_READER,'--context','384','--batch','3','--max-steps','10','--microbatch','1','--threads','2','--backbone-mode','grouped','--hidden-cache-mib','0','--retrieval-aux','.05','--teacher-kl','.03','--status-aux','.03']
            def run_cli(resume=False):
                with ExitStack() as stack:
                    for p in (patch('sys.argv',args),patch.object(train,'directory',return_value=path),patch.object(train,'prepared',side_effect=prepared),patch.object(c,'Sampler',side_effect=fixture_sampler),patch.object(train,'NexusHead',side_effect=fixture_head),patch.object(base,'load_for',side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval())):stack.enter_context(p)
                    if resume:
                        stack.enter_context(patch.object(train,'adapter_info',side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]))
                        stack.enter_context(patch.object(train,'read_checkpoint',side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)))
                    train.main()
            run_cli();info,ck=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck['step'],10)
            reason=ck['sampler']['reasoning'];self.assertGreaterEqual(reason['next'],2);self.assertEqual(ck['training']['curriculum']['recipe'],c.V4_RECIPE)
            self.assertEqual(ck['training']['curriculum']['state_recipe'],sm.STATE_RECIPE)
            sm.validate(reason,384,ck['sampler']['real_prompt_tokens']+ck['sampler']['synthetic_prompt_tokens'])
            args[args.index('--max-steps')+1]='11';args.append('--resume');run_cli(True)
            info2,ck2=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck2['step'],11);self.assertGreaterEqual(ck2['sampler']['reasoning']['next'],reason['next'])
            self.assertEqual(ck2['sampler']['reasoning']['pairs'][:len(reason['pairs'])],reason['pairs'])
            args[args.index('--curriculum')+1]='grounded-v3';args[args.index('--max-steps')+1]='12'
            with self.assertRaises(ValueError):run_cli(True)
            self.assertEqual(read_checkpoint(path,allow_fixture=True)[0],info2)

    def test_n8_objective_alias_only_existing_recipes(self):
        _,_,_,_,cfg=state('head');cfg['reader_policy']=SOURCE_READER
        old=copy.deepcopy(cfg)
        for key,digest in train.N8_AUX_SHA.items():old[key]['implementation_sha']=digest
        new=copy.deepcopy(cfg);train.adopt_n6_aux(new,old);self.assertEqual(new,old)
        train.retrieval_contract(new,for_save=True);train.teacher_contract(new,for_save=True);train.status_contract(new,for_save=True)
        v4=copy.deepcopy(cfg);v4['curriculum']=sampler().manifest;train.adopt_n6_aux(v4,old)
        for key in train.N8_AUX_SHA:self.assertNotEqual(v4[key],old[key])

if __name__=='__main__':unittest.main(verbosity=2)
