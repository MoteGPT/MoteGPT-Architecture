"""Synthetic telemetry/status and actual Tiny CLI lifecycle correctness only."""
import contextlib
import copy
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import uuid
import psutil

from . import telemetry as t,status,preflight,train,base,curriculum,engine,peft
from .test_preflight import Fixture


def config():
    return dict(dataset="a"*64,context=256,peft=peft.spec_metadata(peft.Spec()),copy_policy="source",reader_policy="source-first-v1",refine_steps=2,fixture=True)


def deadline():return (datetime.now(timezone.utc)+timedelta(minutes=3)).isoformat()


def receipt(path,step,targets,slot=0,sha="b"*64):
    d=dict(step=step,targets=targets,slot=slot,sha256=sha)
    (path/"latest.json").write_text(json.dumps(d),encoding="utf-8")
    return d


def committed(s,step,targets,loss=2.5,count=2):
    rows=[([1,4,5,6],2)] if count==2 else [([1,4,5,6,7],2)]
    s.committed(step,targets,rows,count,float(loss),1,False,0.)


def files(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob('*') if p.is_file() and not p.is_symlink()}


def same(a,b):
    import torch
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(same(v,b[k]) for k,v in a.items())
    if isinstance(a,(list,tuple)):return type(a) is type(b) and len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
    return a==b


class TelemetryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="DO_NOT_USE_telemetry_");self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name).resolve();self.run=self.root/'nexus'/'runs'/'fixture_run';self.run.mkdir(parents=True)

    def session(self,max_steps=2,start=0,targets=0):
        return t.Session(self.run,config(),'cpu',max_steps,None,start,targets,None)

    def test_exact_committed_input_target_counters_durable_separation_and_readonly_status(self):
        s=self.session();self.addCleanup(s._close)
        committed(s,1,2)
        a=t.read_session(s.path);self.assertEqual(a['last']['logical_input_tokens'],3);self.assertEqual(a['last']['session_targets'],2)
        self.assertEqual(a['last']['step'],1);self.assertIsNone(a['last']['durable'])
        self.assertEqual(status.recorded_process(s.header)['state'],'RECORDED_PROCESS_MATCH')
        before=files(self.root);r=status.report(self.root,self.run.name,deadline())
        self.assertEqual(r['state'],'RECORDED_PROCESS_ACTIVE');self.assertIsNone(r['latest_checkpoint']);self.assertEqual(files(self.root),before)
        d=receipt(self.run,1,2);s.checkpoint();self.assertEqual(t.read_session(s.path)['last']['durable'],d)
        committed(s,2,5,count=3);d2=receipt(self.run,2,5,slot=1,sha='c'*64);s.checkpoint();s.finish('max_steps')
        a=t.read_session(s.path);o=a['last'];self.assertEqual((o['session_steps'],o['session_targets'],o['logical_input_tokens']),(2,5,7))
        self.assertEqual(o['durable'],d2);self.assertEqual(o['reason'],'max_steps');self.assertEqual(o['last_loss'],2.5)
        before=files(self.root);r=status.report(self.root,self.run.name,deadline());self.assertEqual(files(self.root),before)
        self.assertEqual(r['state'],'TERMINAL_EVENT_OBSERVED');self.assertEqual(r['latest_checkpoint']['verification'],'METADATA_ONLY')
        self.assertEqual(r['session']['durable_comparison'],'MATCH');self.assertEqual(r['session']['session_logical_input_tokens'],7)
        self.assertEqual(r['session']['session_assistant_targets'],5)
        self.assertIsNone(r['session']['conditional_seconds_to_step_cap'])
        self.assertNotIn('rows',a['header']);self.assertNotIn('token_ids',a['last'])

    def test_resume_new_exclusive_session_exact_session_only_inputs(self):
        s=self.session(max_steps=1);committed(s,1,2);receipt(self.run,1,2);s.checkpoint();s.finish('max_steps');orig=s.path.read_bytes()
        r=self.session(max_steps=2,start=1,targets=2);self.addCleanup(r._close);self.assertNotEqual(r.path,s.path)
        committed(r,2,5,count=3);receipt(self.run,2,5,slot=1);r.checkpoint();r.finish('max_steps')
        self.assertEqual(s.path.read_bytes(),orig)
        b=t.read_session(r.path);self.assertEqual((b['header']['start_step'],b['header']['start_targets']),(1,2))
        self.assertEqual((b['last']['session_steps'],b['last']['session_targets'],b['last']['logical_input_tokens'],b['last']['targets']),(1,3,4,5))
        latest=status.report(self.root,self.run.name,deadline());self.assertEqual(latest['session']['session_id'],r.header['session_id'])
        old=status.report(self.root,self.run.name,deadline(),session_id=s.header['session_id']);self.assertEqual(old['session']['session_id'],s.header['session_id']);self.assertEqual(old['session']['durable_comparison'],'DIFFERENT_OBSERVATIONS')

    def test_partial_tail_orphan_vs_invalid_complete_row_fail_closed(self):
        s=self.session();committed(s,1,2);s._close();clean=s.path.read_bytes()
        with s.path.open('ab') as f:f.write(b'{"partial":')
        r=t.read_session(s.path);self.assertTrue(r['partial_tail']);self.assertEqual(r['last']['step'],1)
        fake=lambda h:{'state':'EXITED','pid':h['pid'],'verified_active':False}
        status_info=status.report(self.root,self.run.name,deadline(),process_probe=fake)
        self.assertEqual(status_info['state'],'NO_MATCHING_LIVE_SESSION');self.assertTrue(status_info['session']['partial_tail_ignored']);self.assertIsNone(status_info['session']['terminal_reason'])
        with s.path.open('ab') as f:f.write(b'0}\n')
        with self.assertRaises(ValueError):t.read_session(s.path)
        self.assertEqual(status.report(self.root,self.run.name,deadline())['state'],'SESSION_OBSERVATION_UNKNOWN')
        s.path.write_bytes(clean)
        lines=clean.splitlines();body=t.decode(lines[-1]);body.pop('sha256');body['session_targets']+=1
        lines[-1]=t.canonical(t.seal(body));s.path.write_bytes(b'\n'.join(lines)+b'\n')
        with self.assertRaisesRegex(ValueError,'out-of-order'):t.read_session(s.path)

    def test_no_clobber_link_and_bounded_log_failure_keeps_original(self):
        s=self.session();initial=s.path.read_bytes();self.addCleanup(s._close)
        forced=uuid.UUID(hex=s.header['session_id'])
        with patch.object(t.uuid,'uuid4',return_value=forced),contextlib.redirect_stderr(io.StringIO()):
            self.assertIsNone(t.open_session(self.run,config(),'cpu',2,None,0,0))
        self.assertEqual(s.path.read_bytes(),initial)
        # Failure/cap is best-effort observational only; no destructive cleanup.
        with patch.object(t,'MAX_BYTES',len(initial)+5),contextlib.redirect_stderr(io.StringIO()):committed(s,1,2)
        self.assertIsNone(s.fd);self.assertEqual(s.path.read_bytes(),initial);self.assertEqual(t.read_session(s.path)['last']['step'],0)
        alias=self.run/('telemetry-'+'a'*32+'.jsonl')
        try:alias.symlink_to(s.path)
        except OSError:self.skipTest('Filesystem cannot create fixture symlink')
        with self.assertRaises(ValueError):t.read_session(alias)
        alias.unlink()
        import os
        os.link(s.path,alias)
        with self.assertRaises(ValueError):t.read_session(s.path)
        alias.unlink()
        self.assertEqual(s.path.read_bytes(),initial)

    def test_optional_notice_and_writer_failures_never_mask_actual_training(self):
        with patch('builtins.print',side_effect=BrokenPipeError('fictional closed terminal')):
            s=t.open_session(self.run,config(),'cpu',2,None,0,0)
            self.assertIsNotNone(s);self.assertIsNotNone(s.fd)
            with patch.object(s,'_write',side_effect=RuntimeError('fictional writer failure')):committed(s,1,2)
            self.assertIsNone(s.fd)
            s.finish('error')
        self.assertEqual(t.read_session(s.path)['last']['step'],0)
        q=self.session();self.addCleanup(q._close)
        with patch.object(q,'_emit',side_effect=RuntimeError('fictional finish failure')),patch('builtins.print',side_effect=BrokenPipeError('closed terminal')):
            q.finish('error')
        self.assertIsNone(q.fd)

    def test_rehashed_numeric_extreme_and_impossible_curriculum_fail_safely(self):
        s=self.session();committed(s,1,2);s._close();clean=s.path.read_bytes()
        lines=clean.splitlines();body=t.decode(lines[-1]);body.pop('sha256');body['elapsed_seconds']=5e-324
        lines[-1]=t.canonical(t.seal(body));s.path.write_bytes(b'\n'.join(lines)+b'\n')
        r=status.report(self.root,self.run.name,deadline());self.assertIsNone(r['session']['rates']['session_wall_logical_input_tokens_per_second'])
        json.dumps(r,allow_nan=False)
        body['elapsed_seconds']=1e308;lines[-1]=t.canonical(t.seal(body));s.path.write_bytes(b'\n'.join(lines)+b'\n')
        with self.assertRaises(ValueError):t.read_session(s.path)
        header=t.decode(clean.splitlines()[0]);header.pop('sha256');header['profile']['curriculum_recipe']='grounded-budget-v4-state-v1'
        header['curriculum']={k:0 for k in t.COUNTERS};header['curriculum'].update(state_rows=1,state_targets=3,state_numeric_targets=0,pending_mate=False)
        s.path.write_bytes(t.canonical(t.seal(header))+b'\n')
        with self.assertRaisesRegex(ValueError,'curriculum'):t.read_session(s.path)
        s.path.write_bytes(b'\n'*(1024*1024))
        with self.assertRaises(ValueError):t.read_session(s.path)
        s.path.write_bytes(b'['*2000+b'0'+b']'*2000+b'\n')
        self.assertEqual(status.report(self.root,self.run.name,deadline())['state'],'SESSION_OBSERVATION_UNKNOWN')

    def test_invalid_unsampled_step_never_creates_false_later_observation(self):
        s=self.session(max_steps=4);committed(s,1,2);before=s.path.read_bytes()
        # Second step would normally be unsampled, but a negative interval
        # or incorrect target count must stop telemetry, not be carried ahead.
        with contextlib.redirect_stderr(io.StringIO()):s.committed(2,4,[([1,4,5,6],2)],2,2.5,1,False,-1.)
        self.assertIsNone(s.fd);self.assertEqual(s.path.read_bytes(),before)
        self.assertEqual(t.read_session(s.path)['last']['step'],1)

    def test_recorded_process_pid_reuse_mismatch_denial_no_scan(self):
        s=self.session();self.addCleanup(s._close);h=s.header
        class Reused:
            def create_time(self):return h['process_created']+1
            def cmdline(self):raise AssertionError('Do not access reused process argv')
        self.assertEqual(status.recorded_process(h,lambda pid:Reused())['state'],'PID_REUSED')
        class Other:
            def create_time(self):return h['process_created']
            def cmdline(self):return ['unrelated']
        self.assertEqual(status.recorded_process(h,lambda pid:Other())['state'],'INVOCATION_MISMATCH')
        def denied(pid):raise psutil.AccessDenied(pid)
        def absent(pid):raise psutil.NoSuchProcess(pid)
        self.assertEqual(status.recorded_process(h,denied)['state'],'UNKNOWN')
        self.assertEqual(status.recorded_process(h,absent)['state'],'EXITED')
        real=status.recorded_process(h);self.assertTrue(real['verified_active']);self.assertEqual(real['pid'],h['pid'])

    def test_corrupt_summary_and_status_selection_bounded_explicit_id(self):
        s=self.session();self.addCleanup(s._close)
        with self.assertRaises(ValueError):status.report(self.root,'../foreign',deadline())
        with patch.object(t,'MAX_SESSIONS',0):
            self.assertEqual(status.report(self.root,self.run.name,deadline())['state'],'SESSION_OBSERVATION_UNKNOWN')
            self.assertEqual(status.report(self.root,self.run.name,deadline(),session_id=s.header['session_id'])['state'],'RECORDED_PROCESS_ACTIVE')
        before=files(self.root);other=status.report(self.root,'missing',deadline());self.assertEqual(other['state'],'RUN_NOT_FOUND');self.assertEqual(files(self.root),before)
        with self.assertRaises(ValueError):status.report(self.root,self.run.name,'2000-01-01T00:00:00+00:00')

    def test_explicit_durable_verification_separate_from_process_and_no_writes(self):
        # Reuse the read-only miniature preflight's synthetic pinned-byte
        # fixture, not deserialize fake weights or pretend a real loaded model.
        other=self.root/'preflight';other.mkdir();f=Fixture(other);f.checkpoint('checked')
        before=files(other)
        actual=preflight.health_report
        def health(root,run,deadline,**kw):return actual(root,run,deadline,pins=f.pins,**kw)
        with patch.object(preflight,'health_report',side_effect=health):
            r=status.report(other,'checked',f.deadline,verify_checkpoint=True,now=f.now)
        self.assertEqual(r['state'],'NO_SESSION_OBSERVED');self.assertEqual(r['latest_checkpoint']['verification'],'BYTES_VERIFIED')
        self.assertEqual(files(other),before)
        p=other/'nexus/runs/checked/adapter-0.pt';p.write_bytes(b'changed dummy')
        with patch.object(preflight,'health_report',side_effect=health):
            r=status.report(other,'checked',f.deadline,verify_checkpoint=True,now=f.now)
        self.assertEqual(r['latest_checkpoint']['verification'],'BLOCKED')

    def test_preflight_opt_in_flag_never_smoke_or_run_creation(self):
        other=self.root/'preflight';other.mkdir();f=Fixture(other);before=f.state()
        r=f.report(telemetry=True);self.assertTrue(r['telemetry_requested']);self.assertIn('--telemetry',r['commands']['pilot_args_after_successful_smoke']);self.assertNotIn('--telemetry',r['commands']['smoke_args']);self.assertEqual(f.state(),before)
        r=f.report();self.assertNotIn('--telemetry',r['commands']['pilot_args_after_successful_smoke'])
        f.checkpoint('saved');r=f.report(run='saved',resume=True,telemetry=True)
        self.assertTrue(r['telemetry_requested']);self.assertIn('--telemetry',r['commands']['pilot_args_after_successful_smoke']);self.assertNotIn('--telemetry',r['commands']['smoke_args'])

    def test_n14_exact_aux_alias_uniform_and_balanced_only(self):
        from . import rank_profile as rp
        from .test_rank_profile import setup,TINY_GEOMETRY
        with patch.object(rp,'GEOMETRY',TINY_GEOMETRY):
            net,h,opt,ex,cfg=setup('lora')
            for k,sha in train.N14_AUX_SHA.items():
                c=dict(cfg);c[k]={'implementation_sha':sha}
                self.assertTrue(train.compatible_n14_aux(c,k));self.assertTrue(train.compatible_previous_aux(c,k))
                c[k]={'implementation_sha':train.N13_AUX_SHA[k]};self.assertFalse(train.compatible_previous_aux(c,k))
            c=copy.deepcopy(cfg);c['rank_map']['sites'][0]['rank']+=1;c['teacher_retention']={'implementation_sha':train.N14_AUX_SHA['teacher_retention']}
            self.assertFalse(train.compatible_n14_aux(c,'teacher_retention'))
        c={'peft':peft.spec_metadata(peft.Spec()),'teacher_retention':{'implementation_sha':train.N14_AUX_SHA['teacher_retention']}}
        self.assertTrue(train.compatible_n14_aux(c,'teacher_retention'))

    def test_actual_tiny_cli_telemetry_stop_resume_fatal_and_disabled_exact(self):
        import torch
        from .fixture import Tiny
        from .head import NexusHead,Config
        from .test_state_mix import real_fixture
        from .train import read_checkpoint
        torch.set_num_threads(2)
        roots=self.root/'nexus'/'runs';source=[{'ids':ids,'resp_start':start} for ids,start in real_fixture()]
        sampler_class=curriculum.Sampler
        def sampler(*args,**kw):kw['fixture']=True;return sampler_class(*args,**kw)
        fixed=datetime.fromisoformat('2026-12-24T08:50:00+03:00')
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        def launch(name,total,*,observe=True,resume=False,fault=None):
            path=roots/name;_,args=preflight._profile_args('head-256','cpu',run=name,deadline='2026-12-24T09:15:00+03:00',vram_mib=6144,steps=total,objectives='minimal')
            if observe:args.append('--telemetry')
            if resume:args.append('--resume')
            calls=[];actual=engine.accumulate_step
            def accumulate(*a,**kw):
                calls.append(1)
                if fault=='raise':raise RuntimeError('fictional fatal before update')
                value=actual(*a,**kw)
                if fault=='stop' and len(calls)==2:(path/'STOP').write_text('fixture stop before update')
                return value
            def model(*a,**kw):return Tiny().requires_grad_(False).eval()
            def head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            with contextlib.ExitStack() as st:
                for item in (patch('sys.argv',['nexus.train',*args]),patch.object(train,'datetime',FixedDate),patch.object(train,'directory',return_value=path),
                             patch.object(train,'prepared',return_value=(source,base.TRAIN_SHA)),patch.object(curriculum,'Sampler',side_effect=sampler),
                             patch.object(base,'load_for',side_effect=model),patch.object(train,'NexusHead',side_effect=head),patch.object(engine,'accumulate_step',side_effect=accumulate),
                             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO())):st.enter_context(item)
                if resume:
                    st.enter_context(patch.object(train,'adapter_info',side_effect=lambda x:read_checkpoint(x,allow_fixture=True)[0]))
                    st.enter_context(patch.object(train,'read_checkpoint',side_effect=lambda x,*a,**kw:read_checkpoint(x,allow_fixture=True)))
                train.main()
            return path
        stopped=launch('fixture_stopped',3,fault='stop')
        _,ck=read_checkpoint(stopped,allow_fixture=True);self.assertEqual(ck['step'],1)
        first=next(stopped.glob('telemetry-*.jsonl'));f=t.read_session(first);self.assertTrue(f['header']['profile']['fixture']);self.assertEqual(f['last']['reason'],'stop_file')
        self.assertEqual(f['last']['session_targets'],ck['targets']);self.assertEqual(f['last']['durable']['step'],1)
        self.assertEqual(f['last']['curriculum']['real_targets']+f['last']['curriculum']['grounded_targets']+f['last']['curriculum']['state_targets'],ck['targets'])
        original=first.read_bytes();durable={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in stopped.glob('adapter-*.pt')}
        (stopped/'STOP').unlink() # only this test's explicit synthetic marker
        with self.assertRaisesRegex(RuntimeError,'fictional fatal'):launch('fixture_stopped',3,resume=True,fault='raise')
        for n,h in durable.items():self.assertEqual(hashlib.sha256((stopped/n).read_bytes()).hexdigest(),h)
        logs=[t.read_session(p) for p in stopped.glob('telemetry-*.jsonl')];error=next(x for x in logs if x['last']['reason']=='error')
        self.assertEqual(error['last']['session_steps'],0);self.assertEqual(error['last']['durable']['step'],1)
        resumed=launch('fixture_stopped',3,resume=True);plain=launch('fixture_plain',3,observe=False)
        _,a=read_checkpoint(resumed,allow_fixture=True);_,b=read_checkpoint(plain,allow_fixture=True)
        self.assertEqual((a['step'],a['targets'],a['sampler'],a['training']),(b['step'],b['targets'],b['sampler'],b['training']))
        self.assertTrue(same(a['adapter'],b['adapter']));self.assertTrue(same(a['optimizer'],b['optimizer']));self.assertEqual(first.read_bytes(),original)
        self.assertFalse(list(plain.glob('telemetry-*')))
        third=next(t.read_session(p) for p in stopped.glob('telemetry-*.jsonl') if t.read_session(p)['last']['reason']=='max_steps')
        self.assertEqual((third['header']['start_step'],third['last']['session_steps'],third['last']['step']),(1,2,3))
        self.assertEqual(third['last']['session_targets'],a['targets']-ck['targets']);self.assertEqual(third['last']['durable']['step'],3)

    def test_actual_lora_qlora_cli_telemetry_committed_and_frozen_source(self):
        import torch
        from .fixture import Tiny,frozen_copy
        from .head import NexusHead,Config
        from .test_state_mix import real_fixture
        from .train import read_checkpoint
        torch.set_num_threads(2);roots=self.root/'nexus'/'runs';source=[{'ids':ids,'resp_start':start} for ids,start in real_fixture()]
        sampler_class=curriculum.Sampler
        def sampler(*args,**kw):kw['fixture']=True;return sampler_class(*args,**kw)
        fixed=datetime.fromisoformat('2026-12-24T08:50:00+03:00')
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        for mode in ('lora','qlora'):
            held={}
            def model(spec,device,**kw):
                net=Tiny().requires_grad_(False).eval()
                if mode=='qlora':
                    packed=peft.make_cache(net);peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
                else:peft.attach(net,spec)
                peft.training(net,True);held.update(net=net,before=frozen_copy(net));return net
            def head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            name='fixture_'+mode;path=roots/name
            _,args=preflight._profile_args(mode+'-512','cpu',run=name,deadline='2026-12-24T09:15:00+03:00',vram_mib=6144,steps=1,objectives='minimal');args.append('--telemetry')
            with contextlib.ExitStack() as st:
                for item in (patch('sys.argv',['nexus.train',*args]),patch.object(train,'datetime',FixedDate),patch.object(train,'directory',return_value=path),
                             patch.object(train,'prepared',return_value=(source,base.TRAIN_SHA)),patch.object(curriculum,'Sampler',side_effect=sampler),
                             patch.object(base,'load_for',side_effect=model),patch.object(train,'NexusHead',side_effect=head),
                             contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO())):st.enter_context(item)
                train.main()
            _,ck=read_checkpoint(path,allow_fixture=True);d=t.read_session(next(path.glob('telemetry-*.jsonl')))
            self.assertEqual(d['header']['profile']['mode'],mode);self.assertEqual(d['last']['reason'],'max_steps')
            self.assertEqual((d['last']['step'],d['last']['targets'],d['last']['durable']['sha256']),(1,ck['targets'],t.receipt_summary(path)['sha256']))
            self.assertTrue(all(torch.equal(v,held['net'].state_dict()[k]) for k,v in held['before'].items()))
            self.assertTrue(ck['lora'])

    def test_smoke_prepare_reject_telemetry_before_model_or_run_creation(self):
        with patch.object(base,'load_for',side_effect=AssertionError('no load')),patch.object(base,'load',side_effect=AssertionError('no load')),patch.object(train,'directory',side_effect=AssertionError('no run')),contextlib.redirect_stderr(io.StringIO()):
            for flag in ('--smoke','--prepare-qlora'):
                with patch('sys.argv',['nexus.train',flag,'--telemetry']),self.assertRaises(SystemExit) as exc:train.main()
                self.assertEqual(exc.exception.code,2)


if __name__=='__main__':unittest.main()
