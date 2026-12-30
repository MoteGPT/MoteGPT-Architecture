"""Zero-param source-first latent reader correctness, not a quality benchmark."""
import copy,math,tempfile,unittest
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
import torch
from . import base,train,chat,curriculum as c,grounding as g,retention as r,peft
from .head import NexusHead,Config,Memory,DecodeMemory,LEGACY_READER,SOURCE_READER
from .engine import optimize_step
from .fixture import Tiny,frozen_copy
from . import test_inference as inference_tests
from .test_answerability import state,data
from .test_curriculum import real_fixture
from .train import HOME,save_state,load_state,read_checkpoint


class SourceReaderTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def heads(self,depth=2,status=False):
        cfg=Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384)
        legacy=NexusHead(cfg,copy_policy='source',refine_steps=depth,answerability=status)
        first=NexusHead(cfg,copy_policy='source',refine_steps=depth,answerability=status,reader_policy=SOURCE_READER)
        with torch.no_grad():
            legacy.output.weight.normal_(std=.06);legacy.copy_gate.weight.normal_(std=.03);legacy.copy_gate.bias.zero_()
            if status:legacy.answerability.weight.normal_(std=.04)
        first.load_state_dict(legacy.state_dict());return legacy,first

    def test_exact_no_source_fallback_all_depths_and_gradients(self):
        ids=torch.tensor(base.prompt('Ordinary instruction')+[4,5,6,7])
        positions=torch.arange(len(ids)-4,len(ids))
        for depth in (0,1,2):
            old,new=self.heads(depth,status=True)
            self.assertEqual(list(old.state_dict()),list(new.state_dict()))
            self.assertEqual(sum(p.numel() for p in old.parameters()),sum(p.numel() for p in new.parameters()))
            h=torch.randn(len(ids),24,requires_grad=True);h2=h.detach().clone().requires_grad_()
            a,_=old.rows(h,ids,positions);b,_=new.rows(h2,ids,positions)
            for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
            probe=torch.randn_like(a[0])
            (a[0]*probe).sum().backward();(b[0]*probe).sum().backward()
            torch.testing.assert_close(h.grad,h2.grad,rtol=0,atol=0)
            for x,y in zip(old.parameters(),new.parameters()):
                if x.grad is None:self.assertIsNone(y.grad)
                else:torch.testing.assert_close(x.grad,y.grad,rtol=0,atol=0)
            with torch.no_grad():
                for banktype in (False,True):
                    bank=DecodeMemory(new,h.detach(),ids,len(ids)+2,compact=banktype)
                    ref=DecodeMemory(old,h.detach(),ids,len(ids)+2,compact=banktype)
                    weights=torch.randn(30003,24)
                    torch.testing.assert_close(bank.probabilities(lambda z:z@weights.T),ref.probabilities(lambda z:z@weights.T),rtol=0,atol=0)

    def test_reuse_exact_against_independent_source_mask_and_gradients(self):
        prefix=base.prompt('Which record code?','Code=green. Another code=blue.');ids=torch.tensor(prefix+[4,5,6])
        positions=torch.tensor([len(prefix)-1,len(prefix),len(prefix)+1])
        for depth in (0,1,2):
            old,new=self.heads(depth,status=True)
            h=torch.randn(len(ids),24,requires_grad=True);h2=h.detach().clone().requires_grad_()
            # Legacy independently computes the source pointer; change only
            # its latent bank read mask to the same eligible source set.
            ref=old.transitions(h,ids);ref.read_valid=ref.valid
            actual=new.transitions(h2,ids)
            a=old.rows_from_bank(h,ids,positions,ref);b=new.rows_from_bank(h2,ids,positions,actual)
            for x,y in zip(a,b):torch.testing.assert_close(x,y,rtol=0,atol=0)
            probe=[torch.randn_like(x) for x in a]
            sa=old.status_from_bank(h,ids,positions[:1],ref);sb=new.status_from_bank(h2,ids,positions[:1],actual)
            torch.testing.assert_close(sa,sb,rtol=0,atol=0)
            (sum((x*p).sum() for x,p in zip(a,probe))+sa.square().sum()).backward()
            (sum((x*p).sum() for x,p in zip(b,probe))+sb.square().sum()).backward()
            torch.testing.assert_close(h.grad,h2.grad,rtol=2e-5,atol=3e-6)
            for x,y in zip(old.parameters(),new.parameters()):
                if x.grad is None:self.assertIsNone(y.grad)
                else:torch.testing.assert_close(x.grad,y.grad,rtol=3e-5,atol=4e-6)
            # Teacher-only log-pointer path exact against independent read.
            with torch.no_grad():
                for x,y in zip(old.rows_from_bank(h.detach(),ids,positions,ref,log_pointer=True),new.rows_from_bank(h2.detach(),ids,positions,actual,log_pointer=True)):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)
            # BF16 bank storage still uses identical masks and dtype; reference
            # independent source aggregate and reused source aggregate agree.
            with torch.no_grad():
                for bank in (ref,actual):bank.keys=bank.keys.bfloat16();bank.values=bank.values.bfloat16()
                for x,y in zip(old.rows_from_bank(h.detach(),ids,positions,ref),new.rows_from_bank(h2.detach(),ids,positions,actual)):
                    torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_causal_mixed_queries_and_hop_supervision_alignment(self):
        _,new=self.heads(2)
        rec,row=c.make_record(614,2,384,recipe=c.V3_RECIPE);meta=g.annotate(rec,row)
        ids,start=row;tokens=torch.tensor(ids[:-1]);h=torch.randn(len(tokens),24,requires_grad=True)
        bank=new.transitions(h,tokens);pos=torch.tensor([start-1]);trace,visible=new.retrieval_trace(h,tokens,pos,bank)
        self.assertEqual(len(trace),2);self.assertEqual(g.prepare_batch([row],[meta],2,'source').total_groups,2)
        self.assertTrue(torch.equal(visible,bank.valid[None,:] & (torch.arange(len(tokens)-1)[None,:]<pos[:,None])))
        # Entire final pointer is exactly normalized over the actual latent
        # source mask; duplicate successors remain separate here as designed.
        expected=trace[-1].masked_fill(~visible[None],-torch.inf).softmax(-1).mean(0)
        _,ptr,_=new.rows_from_bank(h,tokens,pos,bank);torch.testing.assert_close(ptr,expected,rtol=0,atol=0)
        future=h.detach().clone();future[start:]=torch.randn_like(future[start:])*1000
        ft=tokens.clone();ft[start:]=15
        after,vis=new.retrieval_trace(future,ft,pos,new.transitions(future,ft))
        self.assertTrue(torch.equal(visible,vis))
        # Raw scores for masked future keys can differ; they must never enter
        # the latent softmax or auxiliary denominator. Compare visible scores
        # and objective, not unrelated intentionally masked raw logits.
        for a,b in zip(trace,after):torch.testing.assert_close(a.masked_fill(~visible[None],0.),b.masked_fill(~visible[None],0.),rtol=0,atol=0)
        groups=g.prepare_batch([row],[meta],2,'source').per_row[0]
        loss,count=g.marginal_loss(trace,visible,groups);self.assertEqual(count,2)
        rival,_=g.marginal_loss(after,vis,groups);torch.testing.assert_close(loss,rival,rtol=0,atol=0);loss.backward()
        self.assertTrue(torch.equal(h.grad[start:],torch.zeros_like(h.grad[start:])))
        # Public heterogeneous queries before/inside/after source: first two
        # have no completed eligible source transition, other queries do.
        result=new.rows_from_bank(h.detach(),tokens,torch.tensor([0,1,2,start-1]),new.transitions(h.detach(),tokens))
        self.assertTrue(torch.equal(result[1][:2],torch.zeros_like(result[1][:2])))
        torch.testing.assert_close(result[1][2:].sum(-1),torch.ones(2))
        with self.assertRaises(ValueError):NexusHead(new.cfg,copy_policy='all',reader_policy=SOURCE_READER)

    def test_source_first_train_resume_and_frozen_all_modes(self):
        rows,meta,rv=data()
        for mode in ('head','lora','qlora'):
            net,head,opt,ex,cfg=state(mode);head.reader_policy=SOURCE_READER;cfg['reader_policy']=SOURCE_READER;frozen=frozen_copy(net)
            loss,count=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta)
            self.assertTrue(math.isfinite(loss))
            with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_source_first_',dir=HOME) as dn:
                path=Path(dn).resolve();save_state(path,head,opt,cfg,1,count,base_model=net)
                nn,nh,no,ne,nc=state(mode)
                with self.assertRaisesRegex(ValueError,'Latent reader differs'):load_state(path,nh,base_model=nn,allow_fixture=True)
                nh.reader_policy=SOURCE_READER;nc['reader_policy']=SOURCE_READER
                self.assertEqual(load_state(path,nh,optimizer=no,configuration=nc,base_model=nn,allow_fixture=True),(1,count))
                x=optimize_step(net,head,opt,rows,'cpu',ex,retrieval_metadata=rv,status_metadata=meta)
                y=optimize_step(nn,nh,no,rows,'cpu',ne,retrieval_metadata=rv,status_metadata=meta)
                self.assertEqual(x,y)
                for p,q in zip((*net.parameters(),*head.parameters()),(*nn.parameters(),*nh.parameters())):torch.testing.assert_close(p,q,rtol=0,atol=0)
                for k,v in frozen.items():self.assertTrue(torch.equal(v,nn.state_dict()[k]),k)
                info,ck=read_checkpoint(path,allow_fixture=True)
                # Explicit weights-only warm start may change profile; normal
                # resume/inference cannot silently mix latent reader policies.
                nn2,nh2,no2,_,_=state(mode)
                with self.assertRaisesRegex(ValueError,"explicitly select"):train.warm_start(info,ck,nh2,nn2,None,"fixture")
                receipt=train.warm_start(info,ck,nh2,nn2,None,"fixture",allow_reader_change=True)
                self.assertEqual((receipt["reader_from"],receipt["reader_to"]),(SOURCE_READER,LEGACY_READER))
                self.assertEqual(len(no2.state),0)

    def test_actual_source_first_train_and_chat_entry(self):
        import sys
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_source_first_cli_",dir=HOME) as dn:
            path=Path(dn).resolve()/"qa_run"
            source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
            def prepared(root,split):self.assertEqual(split,"train");return source,base.TRAIN_SHA
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):return sampler_cls(*args,**kw,fixture=True)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=["nexus.train","--run","fixture","--device","cpu","--curriculum","grounded-v3",
                  "--copy-policy","source","--reader-policy",SOURCE_READER,"--context","256","--batch","3","--max-steps","1",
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
                    self.assertEqual(optimize.call_args.args[1].reader_policy,SOURCE_READER)
            run_cli();info,ck=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck['step'],1);self.assertEqual(ck['training']['reader_policy'],SOURCE_READER)
            args[args.index('--max-steps')+1]='2';args.append('--resume');run_cli(True)
            info,ck=read_checkpoint(path,allow_fixture=True);self.assertEqual(ck['step'],2)
            args[args.index('--reader-policy')+1]=LEGACY_READER;args[args.index('--max-steps')+1]='3'
            with self.assertRaisesRegex(ValueError,'Latent reader differs|Resume config differs'):run_cli(True)
            self.assertEqual(read_checkpoint(path,allow_fixture=True)[0],info)
            chatargs=['nexus.chat','--adapter','fixture','--device','cpu','--threads','2','--limit','2','--prompt','Which code?','--context','Code=green.','--diagnose-source']
            with patch.object(sys,'argv',chatargs),patch.object(chat,'directory',return_value=path),patch.object(chat,'adapter_info',side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]),patch.object(chat,'load_state',side_effect=lambda p,h,**kw:load_state(p,h,allow_fixture=True,**kw)),patch.object(chat,'NexusHead',side_effect=fixture_head),patch.object(base,'load_for',side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()),patch.object(chat,'generate',wraps=chat.generate) as generate:
                chat.main()
            self.assertEqual(generate.call_args.args[1].reader_policy,SOURCE_READER);self.assertIsNotNone(generate.call_args.kwargs['status_callback'])

    def test_actual_cli_warm_start_inherits_reader_or_explicitly_changes(self):
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_reader_warm_cli_",dir=HOME) as dn:
            root=Path(dn).resolve();source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
            sampler_cls=c.Sampler
            def fixture_sampler(*args,**kw):kw['fixture']=True;return sampler_cls(*args,**kw)
            def fixture_head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            common=["nexus.train","--device","cpu","--curriculum","grounded-v3","--copy-policy","source","--context","256","--batch","3","--max-steps","1","--microbatch","1","--threads","2","--backbone-mode","grouped","--hidden-cache-mib","0"]
            def run(args):
                with ExitStack() as stack:
                    for p in (patch("sys.argv",args),patch.object(train,"directory",side_effect=lambda name:root/name),
                        patch.object(train,"prepared",return_value=(source,base.TRAIN_SHA)),patch.object(c,"Sampler",side_effect=fixture_sampler),
                        patch.object(train,"NexusHead",side_effect=fixture_head),patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()),
                        patch.object(train,"read_checkpoint",side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True))):stack.enter_context(p)
                    train.main()
            run(common+["--run","first","--reader-policy",SOURCE_READER]);first,_=read_checkpoint(root/'first',allow_fixture=True)
            run(common+["--run","inherited","--warm-start","first"]);info,_=read_checkpoint(root/'inherited',allow_fixture=True)
            self.assertEqual(info['training']['reader_policy'],SOURCE_READER)
            receipt=info['training']['warm_start'];self.assertEqual((receipt['reader_from'],receipt['reader_to']),(SOURCE_READER,SOURCE_READER))
            self.assertEqual(receipt['sha256'],first['sha256'])
            run(common+["--run","explicit","--warm-start","first","--reader-policy",LEGACY_READER]);info,_=read_checkpoint(root/'explicit',allow_fixture=True)
            self.assertNotIn('reader_policy',info['training']);receipt=info['training']['warm_start']
            self.assertEqual((receipt['reader_from'],receipt['reader_to']),(SOURCE_READER,LEGACY_READER))

    def test_n7_previous_objectives_alias_only_for_legacy_reader(self):
        _,_,_,_,cfg=state('head');old=copy.deepcopy(cfg)
        for key,digest in train.N7_AUX_SHA.items():old[key]['implementation_sha']=digest
        new=copy.deepcopy(cfg);train.adopt_n6_aux(new,old);self.assertEqual(new,old)
        train.retrieval_contract(new,for_save=True);train.teacher_contract(new,for_save=True);train.status_contract(new,for_save=True)
        first=copy.deepcopy(cfg);first['reader_policy']=SOURCE_READER;train.adopt_n6_aux(first,old)
        for key in train.N7_AUX_SHA:self.assertNotEqual(first[key],old[key])
        forged=copy.deepcopy(old);forged['reader_policy']=SOURCE_READER
        for contract in (train.retrieval_contract,train.teacher_contract,train.status_contract):
            with self.assertRaises(ValueError):contract(forged,for_save=True)

    def test_reader_profile_mutation_during_stream_rejected(self):
        model,head=inference_tests.StreamTests.sample('head');head.reader_policy=SOURCE_READER
        prompt=base.prompt('Which code?','Code=green.')
        with patch.object(DecodeMemory,'next_token',return_value=torch.tensor([64])):
            gen=chat.generate(model,head,prompt,3)
            next(gen);head.reader_policy=LEGACY_READER
            with self.assertRaisesRegex(ValueError,'profile changed'):next(gen)
            gen.close()

    def test_actual_max_16k_and_boundaries_all_modes(self):
        checker=inference_tests.LongParityTests();tokens=[6,7]
        for mode in ('head','lora','qlora'):
            model,head=inference_tests.StreamTests.sample(mode);head.reader_policy=SOURCE_READER
            settings=dict(nf4_profile='tiled',nf4_tile_rows=16,nf4_cache_mib=1) if mode=='qlora' else {}
            for length,opts,teacher_kw in ((127,dict(force_chunked=True,window=64,overlap=16),dict(force=True,window=64,overlap=16)),(2047,{},{}),(3071,{},{}),(16382,{},{})):
                prefix=checker.prompt(length);expected=checker.teacher(model,head,prefix,tokens,**teacher_kw)
                compact=checker.collect(model,head,prefix,tokens,decode_profile='compact',**settings,**opts)
                checker.compare_distribution(expected,compact)
                if length!=16382:
                    reference=checker.collect(model,head,prefix,tokens,**opts);checker.compare_distribution(reference,compact)

if __name__=='__main__':unittest.main(verbosity=2)
