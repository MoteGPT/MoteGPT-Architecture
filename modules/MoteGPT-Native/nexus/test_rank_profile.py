"""Static rank map functional correctness, synthetic source only, no benchmarks."""
import copy
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
import torch.nn.functional as F

from . import rank_profile as rp,peft,base,train,engine,chat,tied_w8
from .head import NexusHead,Config,SOURCE_READER
from .fixture import Tiny,frozen_copy
from .engine import Execution,optimize_step

TINY_GEOMETRY=(24,12,48,14)


def spec(mode,last=2,dropout=0.):
    return peft.Spec.create(mode,8,16.,dropout,"all",last,rp.BALANCED if mode!="head" else rp.UNIFORM)


def attach(net,spec):
    if spec.mode=="qlora":
        packed=peft.make_cache(net)
        peft.attach(net,spec,packed_state=packed,expected_content_id=peft.content_id(packed))
    else:peft.attach(net,spec)
    return net


def setup(mode,last=2):
    torch.manual_seed(614)
    net=attach(Tiny().requires_grad_(False).eval(),spec(mode,last))
    peft.training(net,True)
    h=NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),copy_policy="source",reader_policy=SOURCE_READER)
    with torch.no_grad():h.output.weight.normal_(std=.03)
    opt=torch.optim.AdamW(list(h.parameters())+peft.trainable(net),lr=.001)
    ex=Execution(peft_train=mode!="head",backbone_mode="grouped",microbatch=1,query_chunk=4)
    profile,quant=peft.metadata(net)
    cfg=dict(fixture=True,peft=profile,quantized=quant,residual=peft.residual_id(net),
             geometry=ex.geometry(),segments=train.SEGMENT_PROFILE,copy_policy="source",reader_policy=SOURCE_READER)
    manifest=peft.rank_manifest(net)
    if manifest is not None:
        cfg["rank_map"]=manifest;cfg["rank_optimizer_order"]=peft.rank_optimizer_order(net,h,opt)
    return net,h,opt,ex,cfg


def row():
    prompt=base.prompt("What is the code?","Code=violet.")
    return (prompt+base.TOKEN.encode("Violet.").ids+[7376,30001],len(prompt))


class StaticRankTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def test_exact_analytic_map_readonly_export_and_profile_rejections(self):
        manifest=rp.expected_manifest(rp.BALANCED,"lora",8,16.,"all",14)
        self.assertEqual(len(manifest["sites"]),84)
        self.assertEqual((manifest["uniform_trainable_params"],manifest["trainable_params"]),(1863680,1870848))
        self.assertEqual(manifest["trainable_params"]-manifest["uniform_trainable_params"],7168)
        self.assertEqual(manifest["sha256"],rp.digest({k:v for k,v in manifest.items() if k!="sha256"}))
        for site in manifest["sites"]:
            part=site["path"].split(".",3)[3]
            self.assertEqual(site["rank"],rp.RANKS[part])
            self.assertEqual(site["alpha"]/site["rank"],2.)
            self.assertEqual((site["in_features"],site["out_features"]),rp.dimensions()[part])
        with patch("sys.argv",["rank-profile","--mode","lora","--last-layers","14"]),patch("sys.stdout",new_callable=io.StringIO) as out:
            rp.main()
            self.assertEqual(json.loads(out.getvalue()),manifest)
        for args in (("lora",4,16.,0.,"all",14,rp.BALANCED),("lora",8,8.,0.,"all",14,rp.BALANCED),
                     ("qlora",8,16.,0.,"attention",14,rp.BALANCED),("head",8,16.,0.,"all",14,rp.BALANCED),
                     ("lora",8,16.,0.,"all",14,"unknown")):
            with self.assertRaises(ValueError):peft.Spec.create(*args)
        bad=copy.deepcopy(manifest);bad["sites"][0]["rank"]=11
        bad["sha256"]=rp.digest({k:v for k,v in bad.items() if k!="sha256"})
        with self.assertRaisesRegex(ValueError,"Static LoRA rank map"):rp.verify_manifest(bad,manifest)
        # Reordering valid site paths is not the same canonical profile.
        bad=copy.deepcopy(manifest);bad["sites"][:2]=bad["sites"][:2][::-1]
        bad["sha256"]=rp.digest({k:v for k,v in bad.items() if k!="sha256"})
        with self.assertRaises(ValueError):rp.verify_manifest(bad,manifest)

    def test_production_shape_fail_closed_and_uniform_metadata_exact(self):
        net=Tiny().requires_grad_(False).eval()
        with patch.object(peft,"make_cache",side_effect=AssertionError("unsupported geometry must not quantize")):
            with self.assertRaisesRegex(ValueError,"exact pinned backbone geometry"):peft.attach(net,spec("qlora"))
        self.assertFalse(hasattr(net,"_nexus_peft"))
        with self.assertRaises(ValueError):peft.LoRALinear(torch.nn.Linear(24,24),spec("lora"))
        h=attach(Tiny().requires_grad_(False).eval(),peft.Spec())
        self.assertEqual(peft.metadata(h)[0],dict(mode="head",rank=0,alpha=0.,dropout=0.,targets="none",last_layers=0,quant_format="none"))
        self.assertIsNone(peft.rank_manifest(h));self.assertFalse(hasattr(h,"_nexus_rank_map"))
        f=attach(Tiny().requires_grad_(False).eval(),peft.Spec.create("lora",4,8.,0.,"qv",1))
        self.assertNotIn("rank_profile",peft.metadata(f)[0])
        self.assertIsNone(peft.rank_manifest(f))

    def test_actual_balanced_factors_direct_grad_and_teacher_bypass_same_cache(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            original=Tiny().requires_grad_(False).eval()
            packed=peft.make_cache(original);cid=peft.content_id(packed)
            uniform=copy.deepcopy(original)
            peft.attach(uniform,peft.Spec.create("qlora",8,16.,0.,"all",1),packed_state=packed,expected_content_id=cid)
            for mode in ("lora","qlora"):
                net=copy.deepcopy(original);s=spec(mode,last=1,dropout=.15)
                if mode=="qlora":peft.attach(net,s,packed_state=packed,expected_content_id=cid)
                else:peft.attach(net,s)
                manifest=peft.rank_manifest(net)
                self.assertEqual(len(manifest["sites"]),6)
                self.assertEqual(peft.metadata(net)[0]["rank_profile"],rp.BALANCED)
                self.assertEqual(sum(p.numel() for p in peft.trainable(net)),manifest["trainable_params"])
                if mode=="qlora":
                    self.assertEqual(peft.metadata(net)[1],peft.metadata(uniform)[1])
                    self.assertEqual(peft.residual_id(net),peft.residual_id(uniform))
                peft.training(net,False)
                for site in manifest["sites"]:
                    layer=net.get_submodule(site["path"])
                    with torch.no_grad():layer.B.normal_(std=.02)
                    a=layer.A.detach().clone().requires_grad_();b=layer.B.detach().clone().requires_grad_()
                    x=torch.randn(2,3,site["in_features"]).requires_grad_();y=x.detach().clone().requires_grad_()
                    actual=layer(x);ref=layer.base_layer(y)+((F.linear(F.linear(y.float(),a),b))*2.).to(layer.base_layer(y).dtype)
                    torch.testing.assert_close(actual,ref,rtol=0,atol=0)
                    grads=torch.autograd.grad(actual.square().sum(),(x,layer.A,layer.B))
                    expected=torch.autograd.grad(ref.square().sum(),(y,a,b))
                    for g,h in zip(grads,expected):torch.testing.assert_close(g,h,rtol=2e-6,atol=2e-6)
                    self.assertTrue(all(p.grad is None for p in layer.base_layer.parameters()))
                # Teacher disables every actual-rank adapter and active
                # dropout without mutating training mode or RNG state.
                peft.training(net,True);rng=torch.get_rng_state()
                with torch.no_grad(),peft.frozen_teacher():
                    for site in manifest["sites"]:
                        layer=net.get_submodule(site["path"]);x=torch.zeros(2,site["in_features"])
                        torch.testing.assert_close(layer(x),layer.base_layer(x),rtol=0,atol=0)
                self.assertTrue(torch.equal(rng,torch.get_rng_state()))
                peft.training(net,False)
                merged=copy.deepcopy(net);peft.merge_for_inference(merged)
                with torch.inference_mode():
                    tokens=torch.tensor([base.prompt("Hello","Code=green.")])
                    a=net(tokens,2)[0];b=merged(tokens,2)[0]
                    torch.testing.assert_close(a,b,rtol=3e-4,atol=2e-5)
                with self.assertRaises(ValueError):peft.metadata(merged)

    def test_actual_fixed_q_residual_svd_uses_mapped_rank_and_frozen_bytes(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            net=Tiny().requires_grad_(False).eval();net._nexus_verified_source=dict(base.BASE_ID)
            dense={name:layer.weight.clone() for name,_,_,layer in peft.layers(net)}
            packed=peft.make_cache(net);cid=peft.content_id(packed)
            with patch.object(peft,"quantized",return_value=(packed,cid)):
                peft.attach(net,spec("qlora",last=1),initialization="residual-svd-v1",init_seed=71)
            self.assertEqual(peft.metadata(net)[1],cid)
            self.assertEqual(peft.content_id(packed),cid)
            seen=[]
            for site in peft.rank_manifest(net)["sites"]:
                layer=net.get_submodule(site["path"]);quant=layer.base_layer
                before=(dense[site["path"]]-quant.dense()).norm()
                after=(dense[site["path"]]-(quant.dense()+2.*(layer.B@layer.A))).norm()
                self.assertLessEqual(after.item(),before.item()*1.00001)
                self.assertTrue(torch.equal(quant.packed,packed[site["path"]]["packed"]))
                self.assertTrue(torch.equal(quant.scales,packed[site["path"]]["scales"]))
                seen.append(layer.B.abs().sum().item()>0.)
                self.assertEqual(layer.A.shape[0],site["rank"])
            self.assertTrue(any(seen))

    def test_three_modes_save_resume_exact_static_map_and_mutations_reject(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            for mode in ("head","lora","qlora"):
                net,h,opt,ex,cfg=setup(mode);freeze=frozen_copy(net)
                loss,count=optimize_step(net,h,opt,[row()],"cpu",ex)
                with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_rank_") as dn:
                    path=Path(dn).resolve()
                    train.save_state(path,h,opt,cfg,1,count,base_model=net)
                    _,ck=train.read_checkpoint(path,allow_fixture=True)
                    if mode=="head":
                        self.assertNotIn("rank_profile",ck["training"]["peft"]);self.assertNotIn("rank_map",ck["training"])
                    else:
                        self.assertEqual(ck["training"]["rank_map"],peft.rank_manifest(net))
                        wrong=copy.deepcopy(ck);m=wrong["training"]["rank_map"];m["sites"][0]["alpha"]=19.
                        m["sha256"]=rp.digest({k:v for k,v in m.items() if k!="sha256"})
                        with self.assertRaisesRegex(ValueError,"Static LoRA rank map"):train.apply_checkpoint(wrong,h,base_model=net,allow_fixture=True)
                    rn,rh,ro,re,rc=setup(mode)
                    self.assertEqual(train.load_state(path,rh,optimizer=ro,configuration=rc,base_model=rn,allow_fixture=True),(1,count))
                    actual=optimize_step(net,h,opt,[row()],"cpu",ex)
                    resumed=optimize_step(rn,rh,ro,[row()],"cpu",re)
                    self.assertEqual(actual,resumed)
                    for a,b in zip((*net.parameters(),*h.parameters()),(*rn.parameters(),*rh.parameters())):torch.testing.assert_close(a,b,rtol=0,atol=0)
                    for key,v in freeze.items():self.assertTrue(torch.equal(v,rn.state_dict()[key]))
                if mode!="head":
                    first=peft.rank_manifest(net)["sites"][0];layer=net.get_submodule(first["path"])
                    layer.scale=3.
                    with self.assertRaisesRegex(ValueError,"scaling changed"):peft.metadata(net)
                    layer.scale=2.
                    net._nexus_rank_map["sites"][0]["rank"]+=1
                    with self.assertRaisesRegex(ValueError,"Static LoRA rank map"):peft.trainable(net)

    def test_static_frozen_and_optimizer_whitelist_even_with_all_aux_disabled(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            net,h,opt,ex,cfg=setup("lora")
            actual=peft.rank_manifest(net)
            first=net.get_submodule(actual["sites"][0]["path"])
            first.A.requires_grad_(False)
            with self.assertRaisesRegex(ValueError,"trainability"):peft.rank_manifest(net)
            first.A.requires_grad_(True)
            net.base.embed.weight.requires_grad_(True)
            for op in (lambda:peft.trainable(net),lambda:peft.metadata(net),lambda:optimize_step(net,h,opt,[row()],"cpu",ex)):
                with self.assertRaisesRegex(ValueError,"frozen non-adapter"):op()
            net.base.embed.weight.requires_grad_(False)
            bad=torch.optim.SGD(list(h.parameters())+[first.A],lr=.001)
            with patch.object(engine,"accumulate_step",side_effect=AssertionError("optimizer guard before accumulation")):
                with self.assertRaisesRegex(ValueError,"every exact trainable A/B"):
                    optimize_step(net,h,bad,[row()],"cpu",ex)
            self.assertTrue(math.isfinite(optimize_step(net,h,opt,[row()],"cpu",ex)[0]))

    def test_selected_and_unselected_source_layer_type_and_factor_aliases(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            net,h,opt,ex,cfg=setup("qlora",last=1)
            before=frozen_copy(net)
            selected=net.base.blocks[-1].attn
            original=selected.q_proj.base_layer
            selected.q_proj.base_layer=torch.nn.Linear(original.in_features,original.out_features,bias=False).requires_grad_(False)
            with self.assertRaisesRegex(ValueError,"source layer type"):peft.metadata(net)
            selected.q_proj.base_layer=original
            unused=net.base.blocks[0].attn
            original=unused.q_proj
            unused.q_proj=torch.nn.Linear(original.in_features,original.out_features,bias=False).requires_grad_(False)
            with self.assertRaisesRegex(ValueError,"source layer type"):peft.metadata(net)
            unused.q_proj=original
            old=selected.o_proj.A
            for alias in (selected.q_proj.A,torch.nn.Parameter(selected.q_proj.A.detach())):
                selected.o_proj.A=alias
                with self.assertRaisesRegex(ValueError,"alias"):peft.rank_manifest(net)
            selected.o_proj.A=old
            old=selected.q_proj.A
            selected.q_proj.A=torch.nn.Parameter(net.base.embed.weight[:old.shape[0]].detach())
            with self.assertRaisesRegex(ValueError,"storage"):peft.rank_manifest(net)
            selected.q_proj.A=old
            for k,v in before.items():self.assertTrue(torch.equal(v,net.state_dict()[k]),k)

    def test_head_source_and_head_factor_storage_alias_rejected_pre_update_save_load(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            for mode in ("head","lora","qlora"):
                net,h,opt,ex,cfg=setup(mode,last=1)
                original=h.output.weight;before=frozen_copy(net)
                with tempfile.TemporaryDirectory() as dn:
                    p=Path(dn).resolve();train.save_state(p,h,opt,cfg,1,1,base_model=net)
                    _,ck=train.read_checkpoint(p,allow_fixture=True);receipt=(p/"latest.json").read_bytes()
                    tied=net.base.embed.weight
                    h.output.weight=torch.nn.Parameter(tied.flatten()[:original.numel()].view_as(original))
                    aliased=torch.optim.AdamW(list(h.parameters())+peft.trainable(net),lr=.001)
                    with patch.object(engine,"accumulate_step",side_effect=AssertionError("guard must precede gradients")):
                        with self.assertRaisesRegex(ValueError,"storage"):
                            optimize_step(net,h,aliased,[row()],"cpu",ex)
                    with self.assertRaisesRegex(ValueError,"storage"):
                        train.save_state(p,h,aliased,cfg,2,2,base_model=net)
                    with self.assertRaisesRegex(ValueError,"storage"):
                        train.apply_checkpoint(ck,h,base_model=net,allow_fixture=True)
                    self.assertEqual((p/"latest.json").read_bytes(),receipt)
                    self.assertFalse(aliased.state)
                    h.output.weight=original
                if mode!="head":
                    # Even equal-shape distinct Parameter wrappers with the
                    # same full underlying storage must not share head/A/B.
                    first=net.base.blocks[-1].attn.q_proj
                    first.A=torch.nn.Parameter(h.output.weight.detach().flatten()[:first.A.numel()].view_as(first.A))
                    with self.assertRaisesRegex(ValueError,"storage"):
                        peft.rank_optimizer_order(net,h)
                for k,v in before.items():self.assertTrue(torch.equal(v,net.state_dict()[k]),k)

    def test_canonical_optimizer_order_and_saved_slot_shape_before_copy(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            net,h,opt,ex,cfg=setup("lora",last=1)
            _,count=optimize_step(net,h,opt,[row()],"cpu",ex)
            with tempfile.TemporaryDirectory() as dn:
                p=Path(dn).resolve();train.save_state(p,h,opt,cfg,1,count,base_model=net)
                _,ck=train.read_checkpoint(p,allow_fixture=True);receipt=(p/"latest.json").read_bytes()
                rnet,rh,ro,re,rc=setup("lora",last=1)
                snapshot={k:v.clone() for k,v in rh.state_dict().items()};before=frozen_copy(rnet)
                reordered=torch.optim.AdamW(list(rh.parameters())+list(reversed(peft.trainable(rnet))),lr=.001)
                with patch.object(engine,"accumulate_step",side_effect=AssertionError("guard before accumulation")):
                    with self.assertRaisesRegex(ValueError,"canonical order"):
                        optimize_step(rnet,rh,reordered,[row()],"cpu",re)
                with self.assertRaisesRegex(ValueError,"canonical order"):
                    train.save_state(p,rh,reordered,rc,2,count,base_model=rnet)
                with self.assertRaisesRegex(ValueError,"canonical order"):
                    train.apply_checkpoint(ck,rh,optimizer=reordered,configuration=rc,base_model=rnet,allow_fixture=True)
                bad=copy.deepcopy(ck);ids=bad["optimizer"]["param_groups"][0]["params"]
                ids[0]=ids[1]
                with self.assertRaisesRegex(ValueError,"checkpoint order"):
                    train.apply_checkpoint(bad,rh,optimizer=ro,configuration=rc,base_model=rnet,allow_fixture=True)
                bad=copy.deepcopy(ck);slot=next(v for v in bad["optimizer"]["state"].values() if "exp_avg" in v)
                slot["exp_avg"]=torch.zeros(1)
                with self.assertRaisesRegex(ValueError,"shape/dtype/finite"):
                    train.apply_checkpoint(bad,rh,optimizer=ro,configuration=rc,base_model=rnet,allow_fixture=True)
                self.assertEqual((p/"latest.json").read_bytes(),receipt)
                for k,v in snapshot.items():self.assertTrue(torch.equal(v,rh.state_dict()[k]),k)
                for k,v in before.items():self.assertTrue(torch.equal(v,rnet.state_dict()[k]),k)
                self.assertFalse(ro.state);self.assertFalse(reordered.state)

    def test_explicit_head_warm_start_not_implicit_uniform_conversion(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            source,h,opt,ex,cfg=setup("head")
            _,count=optimize_step(source,h,opt,[row()],"cpu",ex)
            with tempfile.TemporaryDirectory() as dn:
                path=Path(dn).resolve()
                train.save_state(path,h,opt,cfg,1,count,base_model=source)
                info,ck=train.read_checkpoint(path,allow_fixture=True)
                target,th,_,_,_=setup("lora")
                with self.assertRaisesRegex(ValueError,"explicit fresh warm-start"):
                    train.apply_checkpoint(ck,th,base_model=target,allow_fixture=True)
                receipt=train.warm_start(info,ck,th,target,None,"fixture")
                self.assertEqual((receipt["rank_from"],receipt["rank_to"]),(rp.UNIFORM,rp.BALANCED))
                for a,b in zip(h.parameters(),th.parameters()):torch.testing.assert_close(a,b,rtol=0,atol=0)
                uniform=Tiny().requires_grad_(False).eval();peft.attach(uniform,peft.Spec.create("lora",8,16.,0.,"all",2))
                ucfg=dict(cfg,peft=peft.metadata(uniform)[0],residual=peft.residual_id(uniform))
                uopt=torch.optim.AdamW(list(h.parameters())+peft.trainable(uniform),lr=.001)
                train.save_state(path,h,uopt,ucfg,2,count,base_model=uniform)
                ui,uc=train.read_checkpoint(path,allow_fixture=True)
                with self.assertRaisesRegex(ValueError,"PEFT profile differs"):train.warm_start(ui,uc,th,target,None,"fixture")
                # Even a direct API may not load differently ranked factors.
                with self.assertRaisesRegex(ValueError,"PEFT checkpoint"):train.apply_checkpoint(uc,th,base_model=target,allow_fixture=True)

    def test_balanced_w8_checked_adapter_deploy_stays_exact_map(self):
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY),patch.object(tied_w8,"CANONICAL_SHAPE",(30003,24)):
            net,h,opt,ex,cfg=setup("lora");cfg["fixture"]=False
            net._nexus_verified_source=dict(base.BASE_ID);peft.training(net,False);h.eval()
            tied_w8.mark_source(net)
            with tempfile.TemporaryDirectory() as dn:
                p=Path(dn).resolve();train.save_state(p,h,opt,cfg,1,1,base_model=net)
                self.assertEqual(train.load_state(p,h,base_model=net,w8_ready=True),(1,1))
            tied_w8.prepare(net,h,"cpu")
            self.assertEqual(peft.rank_manifest(net),cfg["rank_map"])
            list(chat.generate(net,h,base.prompt("Hello","Code=green."),1))
            net._nexus_rank_map["sites"][0]["rank"]+=1
            with self.assertRaisesRegex(ValueError,"Static LoRA rank map"):list(chat.generate(net,h,base.prompt("Hello",""),1))


    def test_balanced_all_five_objectives_exact_checkpoint_resume(self):
        from .test_depth_consistency import state as depth_state,rows_for
        rows,sm,rm,pure,cf,_=rows_for(1)
        kwargs=dict(retrieval_metadata=rm,status_metadata=sm,nll_only=pure,counterfactual_metadata=cf)
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            def fixture(mode):
                torch.manual_seed(614)
                net=attach(Tiny().requires_grad_(False).eval(),spec(mode,last=2))
                peft.training(net,True)
                _,h,_,ex,cfg=depth_state(mode,depth=1)
                opt=torch.optim.AdamW(list(h.parameters())+peft.trainable(net),lr=.001)
                meta,quant=peft.metadata(net)
                cfg.update(peft=meta,quantized=quant,residual=peft.residual_id(net),rank_map=peft.rank_manifest(net),rank_optimizer_order=peft.rank_optimizer_order(net,h,opt))
                return net,h,opt,ex,cfg
            for mode in ("lora","qlora"):
                net,h,opt,ex,cfg=fixture(mode);before=frozen_copy(net)
                loss,count=optimize_step(net,h,opt,rows,"cpu",ex,**kwargs)
                self.assertEqual(ex.last_depth_positions,8)
                self.assertGreater(ex.last_retrieval_groups,0);self.assertGreater(ex.last_teacher_positions,0)
                self.assertGreater(ex.last_status_rows,0);self.assertGreater(ex.last_counterfactual_rows,0)
                with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_rank_aux_") as dn:
                    path=Path(dn).resolve();train.save_state(path,h,opt,cfg,1,count,base_model=net)
                    rn,rh,ro,re,rc=fixture(mode)
                    self.assertEqual(train.load_state(path,rh,optimizer=ro,configuration=rc,base_model=rn,allow_fixture=True),(1,count))
                    h.set_refine_steps(0);rh.set_refine_steps(0)
                    self.assertEqual(optimize_step(net,h,opt,rows,"cpu",ex,**kwargs),optimize_step(rn,rh,ro,rows,"cpu",re,**kwargs))
                    for a,b in zip((*net.parameters(),*h.parameters()),(*rn.parameters(),*rh.parameters())):torch.testing.assert_close(a,b,rtol=0,atol=0)
                    for key,v in before.items():self.assertTrue(torch.equal(v,rn.state_dict()[key]),key)
                old=copy.deepcopy(cfg);old["depth_consistency"]["implementation_sha"]=train.N13_AUX_SHA["depth_consistency"]
                with self.assertRaises(ValueError):train.depth_contract(old,for_save=True)


if __name__=="__main__":unittest.main()
