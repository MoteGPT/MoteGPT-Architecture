"""DO_NOT_USE derived portable fixture; actual Tiny source/adapter only."""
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
import zipfile
import torch

from . import portable,portable_export as export,base,peft,chat,train,engine,encoder,rank_profile as rp
from .fixture import Tiny,frozen_copy
from .head import NexusHead,Config,SOURCE_READER
from .engine import Execution,optimize_step
from .test_local_chat import recorded_stream
from .test_rank_profile import TINY_GEOMETRY


def sha(blob):return hashlib.sha256(blob).hexdigest()


def meta_template(_):
    with torch.device('meta'):return Tiny().requires_grad_(False)


def source():
    torch.manual_seed(614);return Tiny().requires_grad_(False).eval()


def load_fixture(spec,path,receipt,**kw):
    return portable._load_explicit(spec,path,receipt['sha256'],receipt['residual_id'],fixture=True,fixture_quant_id=receipt['quantized'],**kw)


def state_bytes(obj):
    b=io.BytesIO();torch.save(obj,b);return b.getvalue()


def rewrite(path,members,*,compression=zipfile.ZIP_STORED):
    with zipfile.ZipFile(path,'x',compression=compression) as z:
        for name,value in members.items():z.writestr(name,value)
    return sha(path.read_bytes())


def get_members(path):
    with zipfile.ZipFile(path) as z:return {n:z.read(n) for n in z.namelist()}


def trained(dense,mode='uniform'):
    net=copy.deepcopy(dense);packed=peft.make_cache(net);cid=peft.content_id(packed)
    spec=peft.Spec.create('qlora',8,16.,0.,'all',2,rp.BALANCED if mode=='balanced' else rp.UNIFORM)
    peft.attach(net,spec,packed_state=packed,expected_content_id=cid);peft.training(net,True)
    head=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy='source',reader_policy=SOURCE_READER)
    opt=torch.optim.AdamW(list(head.parameters())+peft.trainable(net),lr=.001)
    ex=Execution(peft_train=True,backbone_mode='grouped',microbatch=1,query_chunk=4)
    profile,q=peft.metadata(net);cfg=dict(fixture=True,peft=profile,quantized=q,residual=peft.residual_id(net),geometry=ex.geometry(),segments=train.SEGMENT_PROFILE,copy_policy='source',reader_policy=SOURCE_READER)
    if mode=='balanced':cfg.update(rank_map=peft.rank_manifest(net),rank_optimizer_order=peft.rank_optimizer_order(net,head,opt))
    prompt=base.prompt('Which code?','Code=green.');row=(prompt+base.TOKEN.encode('green').ids+[7376,30001],len(prompt))
    _,count=optimize_step(net,head,opt,[row],'cpu',ex)
    return net,head,opt,ex,cfg,row,count


class DerivedPortableTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)
        self.tmp=tempfile.TemporaryDirectory(prefix='DO_NOT_USE_derived_');self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name).resolve()
        self.dense=source();self.before=frozen_copy(self.dense)

    def bundle(self,name='fixture.zip'):
        path=self.root/name
        with patch.object(portable,'template',side_effect=meta_template):result=export._export_model(self.dense,path,fixture=True)
        self.assertEqual(result['sha256'],sha(path.read_bytes()));self.assertEqual(result['bytes'],path.stat().st_size)
        self.assertTrue(result['fixture']);self.assertTrue(result['inference_only']);self.assertEqual(result['residual_id'],peft.residual_fingerprint(self.dense))
        self.assertTrue(all(torch.equal(v,self.dense.state_dict()[k]) for k,v in self.before.items()))
        self.assertFalse(any(x.name.startswith('.nexus-derived-stage-') for x in self.root.iterdir()))
        return path,result

    def test_exact_tiny_source_export_load_adapter_and_stream_all_static_profiles(self):
        path,r=self.bundle();members=get_members(path);self.assertEqual(set(members),portable.ENTRIES)
        info=json.loads(members['nexus/portable/manifest.json']);self.assertEqual(info['schema'],portable.DERIVED_SCHEMA)
        self.assertEqual(info['source'],portable.FIXTURE_SOURCE);self.assertEqual(info['residual_id'],r['residual_id'])
        # Public production path cannot accept synthetic fixture even with
        # correct external receipt; no tensor member is read.
        spec=peft.Spec.create('qlora',8,16.,0.,'all',2)
        with patch.object(portable,'_load_member',side_effect=AssertionError('fixture must be refused before weights')):
            with self.assertRaisesRegex(ValueError,'fixture not production'):portable.load_explicit(spec,path,r['sha256'],r['residual_id'])
        with patch.object(portable,'template',side_effect=meta_template),patch.object(rp,'GEOMETRY',TINY_GEOMETRY):
            for mode in ('uniform','balanced'):
                net,h,opt,ex,cfg,row,count=trained(self.dense,mode);peft.training(net,False);h.eval()
                p=self.root/('adapter_'+mode);p.mkdir();train.save_state(p,h,opt,cfg,1,count,base_model=net)
                spec=peft.Spec(**cfg['peft']);model=load_fixture(spec,path,r)
                self.assertEqual(peft.metadata(model),peft.metadata(net));self.assertEqual(peft.residual_id(model),r['residual_id'])
                self.assertTrue(model._nexus_derived_inference_only);self.assertEqual(model._nexus_derived_receipt['archive_sha256'],r['sha256'])
                hh=NexusHead(h.cfg,copy_policy='source',reader_policy=SOURCE_READER).eval()
                self.assertEqual(train.load_state(p,hh,base_model=model,allow_fixture=True),(1,count))
                for name,t in net.state_dict().items():torch.testing.assert_close(t,model.state_dict()[name],rtol=0,atol=0)
                for name,t in h.state_dict().items():torch.testing.assert_close(t,hh.state_dict()[name],rtol=0,atol=0)
                query=base.prompt('Which code?','Code=green.');a,ap=recorded_stream(net,h,query,3,compact=True,tiled=True);b,bp=recorded_stream(model,hh,query,3,compact=True,tiled=True)
                self.assertEqual(a,b);self.assertEqual(len(ap),3)
                for x,y in zip(ap,bp):torch.testing.assert_close(x,y,rtol=0,atol=0)
                _,ck=train.read_checkpoint(p,allow_fixture=True)
                for call in (lambda:peft.training(model,True),lambda:peft.trainable(model),lambda:peft.attach(model,spec),
                             lambda:peft.merge_for_inference(model),lambda:engine.optimize_step(model,hh,None,[row],'cpu',ex),
                             lambda:engine.accumulate_step(model,hh,[row],'cpu',ex,count),lambda:engine.hidden_groups(model,[row],'cpu',ex),
                             lambda:engine.teacher_hidden_group(model,[row],[()], 'cpu',ex),lambda:encoder.forward(model,torch.tensor([row[0]])),
                             lambda:train.save_state(None,hh,None,cfg,1,count,base_model=model),
                             lambda:train.apply_checkpoint(ck,hh,optimizer=opt,configuration=cfg,base_model=model,allow_fixture=True),
                             lambda:train.warm_start({},ck,hh,model,None,'fixture')):
                    with self.assertRaisesRegex(ValueError,'derived|inference-only'):call()
                # Still no-grad inference, attached checkpoint read intact.
                peft.training(model,False);list(chat.generate(model,hh,query,1))

    def test_derived_requires_checked_unchanged_target_adapter_and_request_profile(self):
        from .head import DecodeMemory
        path,r=self.bundle();net,h,opt,ex,cfg,row,count=trained(self.dense);p=self.root/'adapter_mark';p.mkdir();train.save_state(p,h,opt,cfg,1,count,base_model=net)
        spec=peft.Spec(**cfg['peft']);query=base.prompt('Which code?','Code=green.')
        with patch.object(portable,'template',side_effect=meta_template):
            model=load_fixture(spec,path,r);hh=NexusHead(h.cfg,copy_policy='source',reader_policy=SOURCE_READER).eval()
            for arbitrary in (None,hh):
                with self.assertRaisesRegex(ValueError,'checked selected adapter'):list(chat.generate(model,arbitrary,query,1))
            # Actual source mutation before selecting an adapter is rejected.
            with torch.no_grad():model.base.embed.weight[0,0].add_(1)
            with self.assertRaisesRegex(ValueError,'source changed'):train.load_state(p,hh,base_model=model,allow_fixture=True)
            model=load_fixture(spec,path,r);portable.prepare_device(model,'cpu')
            self.assertEqual(train.load_state(p,hh,base_model=model,allow_fixture=True),(1,count))
            list(chat.generate(model,hh,query,1))
            with self.assertRaisesRegex(ValueError,'Reload derived'):portable.prepare_device(model,'cpu')
            # New requests cannot silently use a replaced/mutated checked head.
            with torch.no_grad():hh.output.weight[0,0].add_(1)
            with self.assertRaisesRegex(ValueError,'unchanged checked'):list(chat.generate(model,hh,query,1))
            train.load_state(p,hh,base_model=model,allow_fixture=True)
            portable.select_depth(model,hh,1);list(chat.generate(model,hh,query,1))
            hh.set_refine_steps(0)
            with self.assertRaisesRegex(ValueError,'unchanged checked'):list(chat.generate(model,hh,query,1))
            train.load_state(p,hh,base_model=model,allow_fixture=True)
            def next_token(bank,project,forbidden=()):return torch.tensor([base.TOKEN.encode('a').ids[0]],device=bank.keys.device)
            with patch.object(DecodeMemory,'next_token',next_token):
                g=chat.generate(model,hh,query,3)
                self.assertEqual(next(g),'a')
                layer=model.base.blocks[-1].attn.q_proj;old=layer.scale;layer.scale=old+1
                with self.assertRaisesRegex(ValueError,'profile changed'):next(g)
                layer.scale=old
            # Failed reload clears prior mark even if source is unchanged.
            with self.assertRaises(FileNotFoundError):train.load_state(self.root/'missing',hh,base_model=model,allow_fixture=True)
            with self.assertRaisesRegex(ValueError,'checked selected adapter'):list(chat.generate(model,hh,query,1))
            train.load_state(p,hh,base_model=model,allow_fixture=True);list(chat.generate(model,hh,query,1))

    def test_reserved_legacy_filename_never_created_or_explicitly_trusted(self):
        old=self.root/portable.ARCHIVE_NAME.lower()
        with patch.object(peft,'make_cache',side_effect=AssertionError('reserved before quantization')):
            with self.assertRaisesRegex(ValueError,'reserved legacy'):export._export_model(self.dense,old,fixture=True)
        self.assertFalse(old.exists())
        with self.assertRaisesRegex(ValueError,'reserved'):portable.load_explicit(peft.Spec.create('qlora'),old,'0'*64,'1'*64)

    def test_wrong_trusted_sha_residual_member_structure_and_link_reject_before_weights(self):
        path,r=self.bundle();spec=peft.Spec.create('qlora',4,8.,0.,'qv',1)
        with patch.object(portable,'_derived_json',side_effect=AssertionError('wrong outer SHA before manifests')):
            with self.assertRaisesRegex(ValueError,'independent SHA256'):portable._load_explicit(spec,path,'0'*64,r['residual_id'],fixture=True,fixture_quant_id=r['quantized'])
        with patch.object(portable,'_load_member',side_effect=AssertionError('wrong residual before weights')):
            with self.assertRaisesRegex(ValueError,'residual ID'):portable._load_explicit(spec,path,r['sha256'],'0'*64,fixture=True,fixture_quant_id=r['quantized'])
            members=get_members(path);members['unrelated.txt']=b'not allowed';p=self.root/'extra.zip';s=rewrite(p,members)
            with self.assertRaisesRegex(ValueError,'members'):portable._load_explicit(spec,p,s,r['residual_id'],fixture=True,fixture_quant_id=r['quantized'])
            p=self.root/'compressed.zip';s=rewrite(p,get_members(path),compression=zipfile.ZIP_DEFLATED)
            with self.assertRaisesRegex(ValueError,'type/size'):portable._load_explicit(spec,p,s,r['residual_id'],fixture=True,fixture_quant_id=r['quantized'])
        link=self.root/'linked.zip'
        try:link.symlink_to(path)
        except OSError:self.skipTest('Filesystem cannot create fixture symlink')
        with self.assertRaisesRegex(ValueError,'Unsafe'):load_fixture(spec,link,r)
        link.unlink()
        import os
        os.link(path,link)
        with self.assertRaisesRegex(ValueError,'nonlinked'):load_fixture(spec,path,r)
        link.unlink()

    def test_actual_rehashed_wrong_packed_or_residual_never_trust_self_declared_manifest(self):
        path,r=self.bundle();spec=peft.Spec.create('qlora',4,8.,0.,'qv',1)
        for which in ('packed','residual'):
            members=get_members(path);info=json.loads(members['nexus/portable/manifest.json'])
            if which=='packed':
                n='nexus/quantized/pilot20-nf4-g64.pt';payload=torch.load(io.BytesIO(members[n]),weights_only=True)
                name=next(iter(payload['matrices']));payload['matrices'][name]['packed'][0]^=1
                members[n]=state_bytes(payload);info['nf4_sha256']=sha(members[n])
                qi=json.loads(members['nexus/quantized/pilot20-nf4-g64.json']);qi['sha256']=info['nf4_sha256'];members['nexus/quantized/pilot20-nf4-g64.json']=json.dumps(qi).encode()
            else:
                n='nexus/portable/pilot20-residual.pt';payload=torch.load(io.BytesIO(members[n]),weights_only=True)
                name=next(iter(payload['residual']));payload['residual'][name].view(-1)[0]+=1
                members[n]=state_bytes(payload);info['residual_sha256']=sha(members[n])
            members['nexus/portable/manifest.json']=json.dumps(info).encode()
            out=self.root/(which+'.zip');newsha=rewrite(out,members)
            with patch.object(portable,'template',side_effect=meta_template),self.assertRaisesRegex(ValueError,'fingerprint|identity'):
                portable._load_explicit(spec,out,newsha,r['residual_id'],fixture=True,fixture_quant_id=r['quantized'])

    def test_no_clobber_cancel_each_phase_and_late_complete_receipt(self):
        path=self.root/'exists.zip';path.write_bytes(b'preserve me')
        with patch.object(peft,'make_cache',side_effect=AssertionError('no source quantization if collision')):
            with self.assertRaises(ValueError):export._export_model(self.dense,path,fixture=True)
        self.assertEqual(path.read_bytes(),b'preserve me')
        flag=[False];actual=peft.quantize
        def quant(w):out=actual(w);flag[0]=True;return out
        path=self.root/'cancel-quant.zip'
        with patch.object(portable,'template',side_effect=meta_template),patch.object(peft,'quantize',side_effect=quant),self.assertRaises(peft.PreparationCancelled):
            export._export_model(self.dense,path,fixture=True,stop=lambda:flag[0])
        self.assertFalse(path.exists())
        flag[0]=False;actual_copy=export._copy_member
        def copy_member(*a,**kw):actual_copy(*a,**kw);flag[0]=True
        path=self.root/'cancel-pack.zip'
        with patch.object(portable,'template',side_effect=meta_template),patch.object(export,'_copy_member',side_effect=copy_member),self.assertRaises(peft.PreparationCancelled):
            export._export_model(self.dense,path,fixture=True,stop=lambda:flag[0])
        self.assertFalse(path.exists())
        actual_link=export.os.link
        def collide(src,dest):Path(dest).write_bytes(b'external unexpected file');return actual_link(src,dest)
        path=self.root/'collision.zip'
        with patch.object(portable,'template',side_effect=meta_template),patch.object(export.os,'link',side_effect=collide),self.assertRaisesRegex(ValueError,'exclusive|Exclusive'):
            export._export_model(self.dense,path,fixture=True)
        self.assertEqual(path.read_bytes(),b'external unexpected file')
        path=self.root/'unsupported.zip'
        with patch.object(portable,'template',side_effect=meta_template),patch.object(export.os,'link',side_effect=OSError('fictional unsupported hardlink')),self.assertRaises(ValueError):
            export._export_model(self.dense,path,fixture=True)
        self.assertFalse(path.exists())
        flag[0]=False;publish=export._publish
        def late(*args):publish(*args);flag[0]=True
        path=self.root/'late-complete.zip'
        with patch.object(portable,'template',side_effect=meta_template),patch.object(export,'_publish',side_effect=late):r=export._export_model(self.dense,path,fixture=True,stop=lambda:flag[0])
        self.assertTrue(flag[0]);self.assertEqual(r['sha256'],sha(path.read_bytes()))
        self.assertFalse(any(p.name.startswith('.nexus-derived-stage-') for p in self.root.iterdir()))
        self.assertTrue(all(torch.equal(v,self.dense.state_dict()[k]) for k,v in self.before.items()))

    def test_public_export_requires_verified_original_and_resource_deadline_before_load(self):
        path=self.root/'unverified.zip'
        with patch.object(portable,'template',side_effect=AssertionError('unverified before template')):
            with self.assertRaisesRegex(ValueError,'checksum-verified'):export._export_model(self.dense,path)
        self.assertFalse(path.exists())
        import psutil
        with patch.object(psutil,'virtual_memory',return_value=type('M',(),{'available':0})()),patch.object(base,'load',side_effect=AssertionError('memory guard before original source')):
            with self.assertRaisesRegex(ValueError,'RAM'):export.export_original(path)
        with patch('sys.argv',['nexus.portable_export','--output',str(path),'--deadline','2000-01-01T00:00:00+00:00']),patch.object(base,'load',side_effect=AssertionError('deadline before source')),contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit) as ex:export.main()
        self.assertEqual(ex.exception.code,2);self.assertFalse(path.exists())

    def test_actual_chat_explicit_bundle_uses_no_dense_fallback_and_checks_adapter_first(self):
        path,r=self.bundle();net,h,opt,ex,cfg,row,count=trained(self.dense);p=self.root/'adapter';p.mkdir();train.save_state(p,h,opt,cfg,1,count,base_model=net)
        peft.training(net,False);h.eval();info,_=train.read_checkpoint(p,allow_fixture=True);spec=peft.Spec(**cfg['peft'])
        args=['chat','--adapter','fixture','--portable-archive',str(path),'--portable-sha',r['sha256'],'--portable-residual-id',r['residual_id'],'--nf4-profile','tiled','--decode-profile','compact','--prompt','Which code?','--context','Code=green.','--limit','3','--threads','2']
        from . import peft as adapters
        with patch.object(portable,'load_explicit',side_effect=AssertionError('incompatible before file read')),patch.object(base,'load_for',side_effect=AssertionError('no dense source')),contextlib.redirect_stderr(io.StringIO()):
            for bad in ([*args,'--w8-vocab'],[*args,'--portable-nf4'],[*args,'--merge-peft']):
                with patch('sys.argv',bad),self.assertRaises(SystemExit) as ex:chat.main()
                self.assertEqual(ex.exception.code,2)
            wrong=copy.deepcopy(info);wrong['training']['residual']='f'*64
            with patch('sys.argv',args),patch.object(chat,'adapter_info',return_value=wrong),patch.object(adapters,'CANONICAL_NF4_ID',r['quantized']),self.assertRaises(SystemExit) as ex:chat.main()
            self.assertEqual(ex.exception.code,2)
        out=io.StringIO();actual=portable._load_explicit
        def explicit(spec,path,expected_sha,residual_id):return actual(spec,path,expected_sha,residual_id,fixture=True,fixture_quant_id=r['quantized'])
        def fixture_head(**kw):return NexusHead(h.cfg,**kw)
        original_load=train.load_state
        with (patch('sys.argv',args),patch.object(chat,'directory',return_value=p),patch.object(chat,'adapter_info',return_value=info),
              patch.object(adapters,'CANONICAL_NF4_ID',r['quantized']),patch.object(portable,'template',side_effect=meta_template),
              patch.object(portable,'load_explicit',side_effect=explicit) as used,patch.object(base,'load_for',side_effect=AssertionError('no dense fallback')),
              patch.object(chat,'NexusHead',side_effect=fixture_head),patch.object(chat,'load_state',side_effect=lambda *a,**k:original_load(*a,**(k|{'allow_fixture':True}))),contextlib.redirect_stdout(out)):
            chat.main()
        self.assertEqual(used.call_count,1);self.assertIn('inference-only runtime, dense originals not loaded',out.getvalue());self.assertIn('MoteGPT>',out.getvalue())

    def test_exact_n16_alias_and_old_legacy_portable_unchanged_flag(self):
        cfg={'peft':peft.spec_metadata(peft.Spec()),'teacher_retention':{'implementation_sha':train.N16_AUX_SHA['teacher_retention']}}
        self.assertTrue(train.compatible_n16_aux(cfg,'teacher_retention'))
        spec=peft.Spec.create('qlora',4,8.,0.,'qv',1)
        with patch.object(portable,'load',return_value=self.dense) as old,patch.object(portable,'load_explicit',side_effect=AssertionError('no derived auto-discovery')),patch.object(base,'load',side_effect=AssertionError('no dense fallback')):
            self.assertIs(base.load_for(spec,portable_only=True),self.dense);old.assert_called_once_with(spec)


if __name__=='__main__':unittest.main()
