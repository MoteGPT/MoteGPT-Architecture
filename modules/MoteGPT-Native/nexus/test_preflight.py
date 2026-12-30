"""Read-only synthetic source/receipt fixtures; never real weights or a benchmark."""
import copy
from datetime import datetime
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from . import preflight as p


def sha(b):return hashlib.sha256(b).hexdigest()


def write(root,name,raw):
    path=root/name;path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw if isinstance(raw,bytes) else json.dumps(raw).encode())
    return path


def fake_resources(root,device,vram):
    out={"python":"3.11.9","platform":"win32","interpreter":"fixture-python.exe","launcher_interpreter_matches":True,
         "isolated_bytecode":True,"cache_prefix":"fixture-empty-prefix","torch":"2.11.0+cu128","torch_cuda_build":"12.8",
         "tokenizers":"0.23.3","psutil":"7.2.2","host_available_mib":12000,"disk_free_mib":81920}
    if device=="cuda":
        out["cuda"]={"available":True,"device":"fixture RTX","native_bf16":True,"free_mib":7500,"total_mib":8192,
                     "exact_arch_listed":True,"estimated_allocator_cap_mib":min(vram,6144),"capability":[12,0]}
    return out


class Fixture:
    def __init__(self,root):
        self.root=root
        # Exact stable source actually read from the transferred project;
        # all model/data payloads below are dummy bytes for read-only checker.
        for name,expected in p.STABLE_CODE_PINS.items():
            raw=(p.ROOT/name).read_bytes();assert sha(raw)==expected;write(root,name,raw)
        files={}
        for name in ("nexus/__init__.py","nexus/base.py","nexus/train.py","nexus/chat.py","nexus/engine.py","nexus/portable.py","nexus/preflight.py","nexus/rank_profile.py","nexus/telemetry.py","nexus/status.py","nexus/doctor.py","nexus/asset_stage.py","nexus/release_stage.py","nexus/runtime_guard.py","nexus/portable_export.py","nexus/lexical_retrieval.py","nexus/lexical_files.py","nexus_state/__init__.py","nexus_state/rows.py"):
            raw=("# synthetic code fixture "+name).encode()
            write(root,name,raw);files[name]={"after":sha(raw),"before":None}
        self.manifest={"schema":"nexus-patch-v1","revision":"N12","source_archive_sha256":p.SOURCE_ARCHIVE_SHA,
                       "allowed_patch_prefixes":["nexus/","nexus_state/"],"files":files}
        self.manifest_path=write(root,"trusted_patch.json",self.manifest)
        self.manifest_sha=sha(self.manifest_path.read_bytes())
        base={"passes":2}
        for key,name,_ in p.ORIGINALS:
            raw=("synthetic original fixture "+key).encode();write(root,name,raw);base[key]=sha(raw)
        tok=b"fake pinned tokenizer fixture"
        write(root,p.TOKENIZER_FILE,tok);base["tokenizer"]=sha(tok)
        write(root,p.NIGHT_RECEIPT,{"sha256":base["night"],"slot":1,"progress":{"step":227130}})
        train=b'{"fixture":1}\n{"fixture":2}\n'
        write(root,p.TRAIN_FILE,train)
        self.train_sha=sha(train)
        self.train_manifest={"tokenizer":{"sha256":base["tokenizer"]},
                             "outputs":{"train.jsonl":{"sha256":self.train_sha,"examples":2},
                                        "val.jsonl":{"sha256":"0"*64},"test.jsonl":{"sha256":"1"*64}}}
        write(root,p.TRAIN_MANIFEST,self.train_manifest)
        # Sentinels must never be hashed or opened, even when manifest mentions them.
        write(root,"continuation_data/v2-sft/val.jsonl",b"never open val")
        write(root,"continuation_data/v2-sft/test.jsonl",b"never open test")
        nf4id="a"*64;heavy=b"synthetic packed state";small=b"synthetic residual state"
        cfg={"vocab_size":30003,"d_model":768,"n_layer":14,"n_head":12,"n_kv_head":2,
             "head_dim":64,"d_ff":5120,"max_seq_len":2048,"smear":True,"tie_embeddings":True}
        meta={"source":base,"heavy_matrices":84,"residual_tensors":3,"config":cfg,
              "quantized":nf4id,"nf4_sha256":sha(heavy),"residual_sha256":sha(small)}
        qi={"base":base,"format":p.NF4_FORMAT,"sha256":sha(heavy),"content_id":nf4id}
        qdir=root/"nexus"/"portable";qdir.mkdir()
        self.portable=qdir/p.PORTABLE_NAME
        with zipfile.ZipFile(self.portable,"w") as z:
            z.writestr("nexus/quantized/pilot20-nf4-g64.pt",heavy)
            z.writestr("nexus/quantized/pilot20-nf4-g64.json",json.dumps(qi))
            z.writestr("nexus/portable/pilot20-residual.pt",small)
            z.writestr("nexus/portable/manifest.json",json.dumps(meta))
        self.pins=p.Pins(base,self.train_sha,2,sha(self.portable.read_bytes()),self.portable.stat().st_size,nf4id)
        self.now=datetime.fromisoformat("2026-12-24T08:50:00+03:00")
        self.deadline="2026-12-24T09:15:00+03:00"

    def report(self,**kwargs):
        options=dict(stage="head-256",device="cuda",run="fresh",deadline=self.deadline,
                     manifest_path=self.manifest_path,manifest_sha=self.manifest_sha,
                     pins=self.pins,now=self.now,resource_probe=fake_resources)
        options.update(kwargs)
        return p.inspect(self.root,**options)

    def state(self):
        return {x.relative_to(self.root).as_posix():sha(x.read_bytes())
                for x in self.root.rglob("*") if x.is_file()}

    def local_cache(self):
        raw=b"fake local NF4 cache payload"
        write(self.root,p.NF4_STATE,raw)
        write(self.root,p.NF4_RECEIPT,dict(base=self.pins.base,format=p.NF4_FORMAT,
                                         content_id=self.pins.nf4_id,sha256=sha(raw)))

    def checkpoint(self,name,*,mode="head",width=256,status=False,cf=False,balanced=False):
        receipt={"arch":p.ARCH,"base":self.pins.base,"slot":0,"step":7,"targets":28}
        raw=b"dummy adapter bytes, not deserializable"
        receipt["sha256"]=sha(raw)
        body=dict(recipe="grounded-budget-v4-state-v1",split="train",source_sha=self.pins.train_sha,
                  source_count=self.pins.train_count,tokenizer_sha=self.pins.base["tokenizer"],
                  real_target_share=60,seed=17,context=width,fixture=False)
        body["sha256"]=sha(json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
        spec={"mode":mode,"rank":0 if mode=="head" else 8,"alpha":0. if mode=="head" else 16.,
              "dropout":0.,"targets":"none" if mode=="head" else ("all" if balanced else "qv"),"last_layers":0 if mode=="head" else 8,
              "quant_format":p.NF4_FORMAT if mode=="qlora" else "none"}
        cfg=dict(dataset=self.pins.train_sha,segments=p.SEGMENTS,recipe="sft-v2+"+body["recipe"],curriculum=body,peft=spec,quantized=self.pins.nf4_id if mode=="qlora" else None,residual=None if mode=="head" else "b"*64,seed=17,batch=3,
                 context=width,lr=.0003,head_precision="bf16",backbone="grouped",
                 geometry=dict(microbatch=1,token_budget=512,query_chunk=16,activation_checkpoint=mode!="head"),
                 copy_policy="source",reader_policy="source-first-v1",refine_steps=2,refine_schedule="fixed",qlora_init="standard")
        if balanced:
            from . import rank_profile as rp
            spec["rank_profile"]=rp.BALANCED
            cfg["rank_map"]=rp.expected_manifest(rp.BALANCED,mode,8,16.,"all",8)
            cfg["rank_optimizer_order"]=["head.match"]+["backbone."+site["path"]+"."+factor for site in cfg["rank_map"]["sites"] for factor in ("A","B")]
        if status:cfg["answerability_supervision"]={"weight":.03}
        if cf:cfg["counterfactual_supervision"]={"weight":.03}
        receipt["training"]=cfg;receipt["sampler"]={"manifest_sha":body["sha256"],"run_steps":receipt["step"],"run_targets":receipt["targets"],"pair_widths":{},"reasoning":{"pending_width":None}}
        path=write(self.root,f"nexus/runs/{name}/latest.json",receipt)
        write(self.root,f"nexus/runs/{name}/adapter-0.pt",raw)
        write(self.root,f"nexus/runs/{name}/curriculum.json",body)
        return path,receipt


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="DO_NOT_USE_preflight_")
        self.addCleanup(self.temp.cleanup)
        self.f=Fixture(Path(self.temp.name).resolve())

    def test_pins_match_actual_reviewed_runtime(self):
        from . import base,portable,peft
        self.assertEqual(p.PINS.base,base.BASE_ID)
        self.assertEqual(p.PINS.train_sha,base.TRAIN_SHA)
        self.assertEqual((p.PINS.portable_sha,p.PINS.portable_size),(portable.ARCHIVE_SHA,portable.ARCHIVE_SIZE))
        self.assertEqual(p.PINS.nf4_id,peft.CANONICAL_NF4_ID)
        self.assertEqual(p.NF4_FORMAT,peft.FORMAT)

    def test_ready_smoke_only_minimal_and_no_writes_or_heldout_read(self):
        before=self.f.state();seen=[]
        original=p._hash_file
        def hash_file(path,*args,**kw):
            seen.append(path.relative_to(self.f.root).as_posix())
            return original(path,*args,**kw)
        with patch.object(p,"_hash_file",side_effect=hash_file):
            r=self.f.report()
        self.assertEqual(r["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        self.assertTrue(all(x["state"]=="READY_FOR_FUNCTIONAL_SMOKE_ONLY" for x in r["mode_matrix"].values()))
        self.assertTrue(r["checks"]["train"]["ok"]);self.assertEqual(r["checks"]["train"]["examples"],2)
        self.assertFalse(any(x.endswith(("/val.jsonl","/test.jsonl")) for x in seen))
        self.assertEqual(before,self.f.state())
        self.assertFalse((self.f.root/"nexus/runs").exists())
        self.assertEqual(r["checks"]["local_nf4_cache"]["state"],"not-created")
        smoke=r["commands"]["smoke_args"];train=r["commands"]["pilot_args_after_successful_smoke"]
        self.assertIn("--smoke",smoke);self.assertNotIn("--run",smoke)
        self.assertEqual(smoke[smoke.index("--smoke-stop-run")+1],"fresh");self.assertNotIn("--smoke-stop-run",train)
        self.assertEqual(train[train.index("--max-steps")+1],"4")
        self.assertNotIn("--counterfactual-aux",smoke)
        full=self.f.report(objectives="full")
        self.assertIn("--counterfactual-aux",full["commands"]["smoke_args"])
        self.assertEqual(full["objectives"],"full")

    def test_tampered_code_stable_train_manifest_and_no_commands(self):
        root=self.f.root
        path=root/"nexus/chat.py";before=path.read_bytes();path.write_bytes(b"bad")
        r=self.f.report();self.assertFalse(r["checks"]["patch"]["ok"]);self.assertIsNone(r["commands"]["smoke_args"])
        path.write_bytes(before)
        extra=write(root,"nexus/foreign.py",b"unexpected")
        self.assertFalse(self.f.report()["checks"]["patch"]["ok"]);self.assertTrue(extra.exists());extra.unlink()
        stable=root/"model.py";before=stable.read_bytes();stable.write_bytes(b"bad")
        self.assertFalse(self.f.report()["checks"]["stable_code"]["ok"]);stable.write_bytes(before)
        train=root/p.TRAIN_FILE;before=train.read_bytes();train.write_bytes(b"modified")
        r=self.f.report();self.assertFalse(r["checks"]["train"]["ok"]);self.assertEqual(r["selected_state"],"BLOCKED")
        train.write_bytes(before)
        bad=copy.deepcopy(self.f.train_manifest);bad["outputs"]["train.jsonl"]["examples"]=3
        write(root,p.TRAIN_MANIFEST,bad)
        self.assertFalse(self.f.report()["checks"]["train"]["ok"])
        self.assertFalse(self.f.report(manifest_sha="f"*64)["checks"]["patch"]["ok"])
        self.assertFalse(self.f.report(manifest_path=None,manifest_sha=None)["checks"]["patch"]["ok"])

    def test_import_shadows_interpreter_and_cache_prefix_refuse(self):
        for name,check in (("nexus/train/__init__.py","patch"),("nexus/portable/__init__.py","patch"),
                           ("nexus/engine.cp311-win_amd64.pyd","patch"),("nexus/train.pyc","patch"),
                           ("model/__init__.py","stable_code"),("architecture.py","stable_code"),("v2/__init__.py","stable_code"),
                           ("v25/architecture.pyd","stable_code")):
            path=write(self.f.root,name,b"foreign executable fixture")
            with patch.object(p,"probe_resources",side_effect=AssertionError("Untrusted resource import")):
                r=self.f.report(resource_probe=lambda *a: self.fail("Runtime probe must not execute after shadow rejection"))
            self.assertFalse(r["checks"][check]["ok"],name);self.assertEqual(r["selected_state"],"BLOCKED")
            self.assertIn("probe_skipped",r["resources"])
            self.assertTrue(path.exists());path.unlink()
        self.assertEqual(self.f.report()["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        def wrong(root,device,vram):
            out=fake_resources(root,device,vram);out["launcher_interpreter_matches"]=False;out["isolated_bytecode"]=False
            return out
        r=self.f.report(resource_probe=wrong)
        joined=" ".join(r["mode_matrix"]["head"]["blockers"])
        self.assertIn(".win Python",joined);self.assertIn("pycache_prefix",joined)
        self.assertIsNone(r["commands"]["python_argv_prefix"])
        good=self.f.report()
        self.assertIn("-E",good["commands"]["python_argv_prefix"])
        self.assertIn("-s",good["commands"]["python_argv_prefix"])
        self.assertIn("utf8",good["commands"]["python_argv_prefix"])
        self.assertIn("-B",good["commands"]["python_argv_prefix"])

    def test_portable_only_on_original_absence_and_local_cache_evidence(self):
        root=self.f.root
        base_path=root/p.ORIGINALS[0][1];raw=base_path.read_bytes()
        base_path.write_bytes(b"changed but still present")
        r=self.f.report(stage="qlora-512",objectives="full")
        self.assertTrue(r["checks"]["portable_nf4"]["ok"])
        self.assertFalse(r["checks"]["original"]["ok"])
        self.assertTrue(r["checks"]["original"]["original_files_present"])
        self.assertEqual(r["selected_state"],"BLOCKED")
        base_path.unlink()
        r=self.f.report(stage="qlora-512")
        self.assertEqual(r["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        self.assertEqual(r["mode_matrix"]["qlora"]["source"],"trusted-portable-nf4")
        self.assertEqual(r["mode_matrix"]["head"]["state"],"BLOCKED")
        self.f.portable.write_bytes(b"damaged")
        self.assertEqual(self.f.report(stage="qlora-512")["selected_state"],"BLOCKED")
        base_path.write_bytes(raw)
        self.f.local_cache()
        r=self.f.report(stage="qlora-512")
        self.assertEqual(r["checks"]["local_nf4_cache"]["state"],"receipt-consistent")
        self.assertIn("NOT independent",r["checks"]["local_nf4_cache"]["evidence"])
        self.assertEqual(r["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        (root/p.NF4_RECEIPT).unlink()
        r=self.f.report(stage="qlora-512")
        self.assertEqual(r["selected_state"],"BLOCKED")
        self.assertEqual(r["mode_matrix"]["head"]["state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        self.assertTrue((root/p.NF4_STATE).exists())

    def test_memory_oom_bf16_arch_disk_and_deadline_blocks(self):
        def low(root,device,vram):
            out=fake_resources(root,device,vram)
            out["cuda"]["estimated_allocator_cap_mib"]=1024
            out["host_available_mib"]=512;out["disk_free_mib"]=50
            return out
        r=self.f.report(resource_probe=low)
        self.assertEqual(r["selected_state"],"BLOCKED")
        b=" ".join(r["mode_matrix"]["head"]["blockers"])
        self.assertIn("RAM",b);self.assertIn("disk",b);self.assertIn("1536",b)
        self.assertIsNone(r["commands"]["pilot_args_after_successful_smoke"])
        def unsupported(root,device,vram):
            out=fake_resources(root,device,vram);out["cuda"]["native_bf16"]=False
            return out
        self.assertIn("Native CUDA BF16 unavailable",self.f.report(resource_probe=unsupported)["mode_matrix"]["head"]["blockers"])
        def unlisted(root,device,vram):
            out=fake_resources(root,device,vram);out["cuda"]["exact_arch_listed"]=False
            return out
        self.assertTrue(any("architecture" in w for w in self.f.report(resource_probe=unlisted)["mode_matrix"]["head"]["warnings"]))
        for now,deadline in (("2026-12-24T08:39:59+03:00",self.f.deadline),
                             ("2026-12-24T14:46:00+03:00","2026-12-24T15:00:00+03:00"),
                             ("2026-12-24T08:50:00+03:00","2026-12-24T14:46:00+03:00"),
                             ("2026-12-24T08:50:00+03:00","2026-12-24T08:51:00+03:00")):
            r=self.f.report(now=datetime.fromisoformat(now),deadline=deadline)
            self.assertEqual(r["selected_state"],"BLOCKED")
            self.assertIsNone(r["commands"]["smoke_args"])

    def test_exact_saved_resume_warmstart_stop_and_receipt_tampering(self):
        path,receipt=self.f.checkpoint("saved",status=True,cf=True)
        r=self.f.report(run="saved",resume=True)
        self.assertEqual(r["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        command=r["commands"]["pilot_args_after_successful_smoke"]
        self.assertIn("--resume",command);self.assertEqual(command[command.index("--max-steps")+1],"11")
        self.assertEqual(command[command.index("--seed")+1],"17")
        self.assertIn("--counterfactual-aux",command);self.assertIn("--status-aux",command)
        self.assertNotIn("--resume",r["commands"]["smoke_args"])
        smoke=r["commands"]["smoke_args"];self.assertEqual(smoke[smoke.index("--smoke-stop-run")+1],"saved");self.assertNotIn("--smoke-stop-run",command)
        self.assertEqual(self.f.report(run="saved")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(run="saved",resume=True,stage="head-512")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(run="saved",resume=True,objectives="minimal")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(warm_start="saved")["selected_state"],"BLOCKED")
        warm=self.f.report(warm_start="saved",stage="head-512",objectives="full")
        self.assertEqual(warm["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        self.assertIn("--warm-start",warm["commands"]["pilot_args_after_successful_smoke"])
        smoke=warm["commands"]["smoke_args"];self.assertEqual(smoke[smoke.index("--smoke-stop-run")+1],"fresh");self.assertNotIn("--warm-start",smoke)
        self.assertNotIn("--resume",warm["commands"]["pilot_args_after_successful_smoke"])
        stop=write(self.f.root,"nexus/runs/saved/STOP",b"stop")
        stopped=self.f.report(run="saved",resume=True,health_run="saved")
        self.assertEqual(stopped["selected_state"],"BLOCKED");self.assertTrue(stopped["checks"]["health"]["stop_marker"])
        self.assertTrue(stop.exists());stop.unlink()
        bad=copy.deepcopy(receipt);bad["sampler"]["run_steps"]=8
        path.write_text(json.dumps(bad))
        self.assertEqual(self.f.report(run="saved",resume=True)["selected_state"],"BLOCKED")
        path.write_text(json.dumps(receipt))
        p0=path.parent/"adapter-0.pt";p0.write_bytes(b"tampered")
        self.assertFalse(self.f.report(health_run="saved")["checks"]["health"]["ok"])

    def test_warm_pending_width_custom_seed_share_and_curriculum_receipt(self):
        path,receipt=self.f.checkpoint("prior",width=512)
        curr=receipt["training"]["curriculum"];curr["real_target_share"]=70
        body={k:v for k,v in curr.items() if k!="sha256"}
        curr["sha256"]=sha(json.dumps(body,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode())
        receipt["sampler"]["manifest_sha"]=curr["sha256"]
        receipt["sampler"]["reasoning"]["pending_width"]=512
        path.write_text(json.dumps(receipt));cm=write(self.f.root,"nexus/runs/prior/curriculum.json",curr)
        self.assertEqual(self.f.report(warm_start="prior",stage="head-256")["selected_state"],"BLOCKED")
        r=self.f.report(warm_start="prior",stage="head-1024")
        self.assertEqual(r["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        for args in (r["commands"]["smoke_args"],r["commands"]["pilot_args_after_successful_smoke"]):
            self.assertEqual(args[args.index("--seed")+1],"17")
            self.assertEqual(args[args.index("--real-target-share")+1],"70")
        cm.unlink()
        self.assertEqual(self.f.report(warm_start="prior",stage="head-1024")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(warm_start="qa_prior",stage="head-1024")["selected_state"],"BLOCKED")

    def test_health_only_verifies_no_source_and_deadline(self):
        path,_=self.f.checkpoint("finished")
        seen=[];original=p._hash_file
        def track(path,*a,**kw):
            seen.append(path.relative_to(self.f.root).as_posix());return original(path,*a,**kw)
        before=self.f.state()
        with patch.object(p,"_hash_file",side_effect=track):
            result=p.health_report(self.f.root,"finished","2026-12-24T15:00:00+03:00",pins=self.f.pins,
                                   now=datetime.fromisoformat("2026-12-24T14:46:00+03:00"))
        self.assertEqual(result["state"],"RECEIPT_VERIFIED")
        self.assertEqual(seen,["nexus/runs/finished/adapter-0.pt"])
        self.assertEqual(before,self.f.state())
        with self.assertRaises(ValueError):p.health_report(self.f.root,"finished",self.f.deadline,pins=self.f.pins,
                                now=datetime.fromisoformat("2026-12-24T09:15:00+03:00"))
        (path.parent/"adapter-0.pt").write_bytes(b"bad")
        self.assertEqual(p.health_report(self.f.root,"finished",self.f.deadline,pins=self.f.pins,now=self.f.now)["state"],"BLOCKED")

    def test_explicit_balanced_stage_and_exact_rank_receipt(self):
        default=self.f.report(stage="lora-512")
        args=default["commands"]["smoke_args"]
        self.assertEqual(args[args.index("--lora-targets")+1],"qv")
        self.assertNotIn("--lora-rank-profile",args)
        balanced=self.f.report(stage="lora-512",rank_profile="balanced-qo-v1")
        args=balanced["commands"]["smoke_args"]
        self.assertEqual(args[args.index("--lora-targets")+1],"all")
        self.assertEqual(args[args.index("--lora-rank-profile")+1],"balanced-qo-v1")
        self.assertTrue(any("NOT the morning qv-only" in w for w in balanced["mode_matrix"]["lora"]["warnings"]))
        self.assertEqual(self.f.report(rank_profile="balanced-qo-v1")["selected_state"],"BLOCKED")
        path,receipt=self.f.checkpoint("rank_saved",mode="lora",width=512,balanced=True)
        report=self.f.report(run="rank_saved",resume=True,stage="lora-512")
        self.assertEqual(report["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        args=report["commands"]["pilot_args_after_successful_smoke"]
        self.assertEqual(args[args.index("--lora-rank-profile")+1],"balanced-qo-v1")
        self.assertEqual(self.f.report(run="rank_saved",resume=True,stage="lora-512",rank_profile="uniform-v1")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(warm_start="rank_saved",stage="lora-512")["selected_state"],"BLOCKED")
        self.assertEqual(self.f.report(warm_start="rank_saved",stage="lora-512",rank_profile="balanced-qo-v1")["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
        from . import rank_profile as rp
        bad=copy.deepcopy(receipt);m=bad["training"]["rank_map"]
        m["sites"][0]["rank"]=11;m["sha256"]=rp.digest({k:v for k,v in m.items() if k!="sha256"})
        path.write_text(json.dumps(bad))
        self.assertEqual(self.f.report(run="rank_saved",resume=True,stage="lora-512")["selected_state"],"BLOCKED")

    def test_n19_objective_receipts_allow_only_exact_pins_rank_and_configuration(self):
        from . import train,peft,rank_profile as rp
        from .test_rank_profile import setup,TINY_GEOMETRY
        with patch.object(rp,"GEOMETRY",TINY_GEOMETRY):
            _,_,_,_,cfg=setup("lora")
            old=copy.deepcopy(cfg);new=copy.deepcopy(cfg)
            for key,sha in train.N19_AUX_SHA.items():
                old[key]={"implementation_sha":sha,"weight":.03}
                new[key]={"implementation_sha":"e"*64,"weight":.03}
                self.assertTrue(train.compatible_n19_aux(old,key))
                bad=copy.deepcopy(old);bad[key]["implementation_sha"]="f"*64
                self.assertFalse(train.compatible_previous_aux(bad,key))
                bad=copy.deepcopy(old);bad["rank_map"]["sites"][0]["rank"]+=1
                self.assertFalse(train.compatible_n19_aux(bad,key))
            altered=copy.deepcopy(new);altered["teacher_retention"]["weight"]=.07
            train.adopt_n6_aux(altered,old)
            self.assertNotEqual(altered["teacher_retention"],old["teacher_retention"])
            train.adopt_n6_aux(new,old);self.assertEqual(new,old)

    def test_smoke_proposal_cancels_stale_stop_without_reading_checkpoint_or_creating_run(self):
        from . import train,base
        from contextlib import ExitStack
        fixed=self.f.now
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        command=self.f.report(device="cpu",run="night_target")["commands"]["smoke_args"]
        marker=write(self.f.root,"nexus/runs/night_target/STOP",b"fixture user STOP")
        before=self.f.state()
        with ExitStack() as stack:
            stack.enter_context(patch("sys.argv",["nexus.train",*command]))
            stack.enter_context(patch.object(train,"datetime",FixedDate))
            stack.enter_context(patch.object(train,"HOME",self.f.root/"nexus"))
            stack.enter_context(patch.object(base,"load_for",side_effect=AssertionError("Must not load")))
            stack.enter_context(patch.object(train,"open_run",side_effect=AssertionError("Must not lock/create")))
            err=stack.enter_context(patch("sys.stderr",new_callable=io.StringIO))
            with self.assertRaises(SystemExit) as exc:train.main()
            self.assertEqual(exc.exception.code,2);self.assertIn("Deadline/STOP before model preparation",err.getvalue())
        self.assertEqual(self.f.state(),before);self.assertEqual(marker.read_bytes(),b"fixture user STOP")

    def test_named_smoke_stop_arrives_during_source_preparation(self):
        from . import train,base,peft
        home=self.f.root/"nexus";marker=home/"runs"/"selected"/"STOP"
        def become_stopped(spec,device,*,stop,**kw):
            self.assertFalse(stop());self.assertFalse(marker.parent.exists())
            marker.parent.mkdir(parents=True);marker.write_bytes(b"fixture stop")
            peft.check_preparation(stop,"after read-only selection")
            self.fail("STOP was ignored")
        with (patch("sys.argv",["nexus.train","--smoke","--smoke-stop-run","selected"]),
              patch.object(train,"HOME",home),patch.object(base,"load_for",side_effect=become_stopped),
              patch.object(train,"open_run",side_effect=AssertionError("Smoke must not lock/create")),
              patch("sys.stderr",new_callable=io.StringIO) as err):
            with self.assertRaises(SystemExit) as exc:train.main()
            self.assertEqual(exc.exception.code,2);self.assertIn("after read-only selection",err.getvalue())
        self.assertEqual(list(marker.parent.iterdir()),[marker]);self.assertEqual(marker.read_bytes(),b"fixture stop")

    def test_smoke_anchor_cannot_steer_training_or_standalone_preparation(self):
        from . import train,base
        for args in (["--smoke-stop-run","selected"],["--prepare-qlora","--smoke-stop-run","selected"],
                     ["--smoke","--run","dec24-nexus","--smoke-stop-run","selected"],
                     ["--smoke","--run","other","--smoke-stop-run","selected"]):
            with (patch("sys.argv",["nexus.train",*args]),patch.object(base,"load_for",side_effect=AssertionError("No loading")),
                  patch("sys.stderr",new_callable=io.StringIO) as err):
                with self.assertRaises(SystemExit) as exc:train.main()
                self.assertEqual(exc.exception.code,2);self.assertIn("unambiguous smoke-only",err.getvalue())

    def test_proposed_commands_actual_cpu_smoke_all_modes(self):
        from . import train,base,peft,rank_profile as rp
        from .fixture import Tiny
        from .head import NexusHead,Config
        import torch
        fixed=self.f.now
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        def model(spec,*args,**kw):
            net=Tiny().requires_grad_(False)
            if spec.mode=="qlora":
                state=peft.make_cache(net)
                peft.attach(net,spec,packed_state=state,expected_content_id=peft.content_id(state))
            else:peft.attach(net,spec)
            peft.training(net,True)
            return net
        def head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
        for stage,objective,rank_profile in (("head-256","minimal",None),("head-256","full",None),
                ("lora-512","full",None),("qlora-512","full",None),("head-256","full-depth",None),
                ("lora-512","full-depth",None),("qlora-512","full-depth",None),
                ("lora-512","full-depth","balanced-qo-v1"),("qlora-512","full-depth","balanced-qo-v1")):
            report=self.f.report(stage=stage,device="cpu",objectives=objective,rank_profile=rank_profile)
            self.assertEqual(report["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY")
            command=report["commands"]["smoke_args"]
            before=list(self.f.root.rglob("*"))
            with (patch("sys.argv",["nexus.train",*command]),patch.object(train,"datetime",FixedDate),patch.object(rp,"GEOMETRY",(24,12,48,14)),
                 patch.object(base,"load_for",side_effect=model),patch.object(train,"NexusHead",side_effect=head),
                 patch.object(train,"directory",return_value=self.f.root/"no_run_created"),
                 patch("sys.stdout",new_callable=io.StringIO) as out):
                train.main()
                self.assertIn("PASS: Pilot20 source weights frozen",out.getvalue())
                if objective=="full-depth":self.assertIn("Verified shallow consistency smoke",out.getvalue())
                if rank_profile is not None:self.assertIn("Static LoRA balanced-qo-v1",out.getvalue())
            self.assertEqual(before,list(self.f.root.rglob("*")))
            self.assertFalse((self.f.root/"no_run_created").exists())


    def test_actual_stop_transaction_resume_and_fatal_snapshot_preserved(self):
        # Actual CPU Tiny training path, intentional synthetic filesystem STOP
        # and injected fatal errors; no user source, no benchmark or real GPU.
        import torch
        from contextlib import ExitStack
        from . import train,base,curriculum,engine
        from .fixture import Tiny
        from .head import NexusHead,Config
        from .test_state_mix import real_fixture
        from .train import read_checkpoint
        fixed=self.f.now
        class FixedDate(datetime):
            @classmethod
            def now(cls,tz=None):return fixed.astimezone(tz) if tz else fixed.replace(tzinfo=None)
        roots=self.f.root/"actual_fixture_runs";roots.mkdir()
        source=[{"ids":ids,"resp_start":start} for ids,start in real_fixture()]
        sampler_class=curriculum.Sampler
        def sampler(*args,**kw):
            kw["fixture"]=True
            return sampler_class(*args,**kw)
        def model(*args,**kw):return Tiny().requires_grad_(False).eval()
        def head(**kw):return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
        def prepared(_,split):
            self.assertEqual(split,"train")
            return source,base.TRAIN_SHA
        def launch(name,total,*,resume=False,fault=None):
            path=roots/name
            _,args=p._profile_args("head-256","cpu",run=name,deadline=self.f.deadline,
                                   vram_mib=6144,steps=total,objectives="minimal")
            if resume:args.append("--resume")
            original=engine.accumulate_step
            calls=[]
            def accumulate(*a,**kw):
                calls.append(1)
                if fault=="oom":raise torch.cuda.OutOfMemoryError("synthetic fatal on CPU fixture")
                result=original(*a,**kw)
                if fault=="stop" and len(calls)==2:
                    (path/"STOP").write_text("fixture stop before optimizer.step")
                return result
            real_step=torch.optim.AdamW.step
            def poison(optimizer,*args,**kwargs):
                result=real_step(optimizer,*args,**kwargs)
                with torch.no_grad():optimizer.param_groups[0]["params"][0].fill_(float("nan"))
                return result
            with ExitStack() as stack:
                for item in (patch("sys.argv",["nexus.train",*args]),patch.object(train,"datetime",FixedDate),
                             patch.object(train,"directory",return_value=path),patch.object(train,"prepared",side_effect=prepared),
                             patch.object(curriculum,"Sampler",side_effect=sampler),patch.object(base,"load_for",side_effect=model),
                             patch.object(train,"NexusHead",side_effect=head),patch.object(engine,"accumulate_step",side_effect=accumulate),
                             patch("sys.stdout",new_callable=io.StringIO)):
                    stack.enter_context(item)
                if resume:
                    stack.enter_context(patch.object(train,"adapter_info",side_effect=lambda x:read_checkpoint(x,allow_fixture=True)[0]))
                    stack.enter_context(patch.object(train,"read_checkpoint",side_effect=lambda x,*a,**kw:read_checkpoint(x,allow_fixture=True)))
                if fault=="nonfinite":stack.enter_context(patch.object(torch.optim.AdamW,"step",poison))
                train.main()
            return path
        stopped=launch("fixture_stopped",3,fault="stop")
        info,ck=read_checkpoint(stopped,allow_fixture=True)
        self.assertEqual((ck["step"],ck["sampler"]["run_steps"]),(1,1))
        self.assertEqual(ck["targets"],ck["sampler"]["run_targets"])
        self.assertTrue((stopped/"STOP").exists())
        durable={x.name:sha(x.read_bytes()) for x in stopped.glob("adapter-*.pt")}
        durable["latest.json"]=sha((stopped/"latest.json").read_bytes())
        # Only the test's own synthetic STOP is explicitly removed. Preflight
        # and production code never delete a user's STOP for them.
        (stopped/"STOP").unlink()
        for fault,error in (("oom",torch.cuda.OutOfMemoryError),("nonfinite",RuntimeError)):
            with self.assertRaises(error):launch("fixture_stopped",3,resume=True,fault=fault)
            for name,digest in durable.items():self.assertEqual(sha((stopped/name).read_bytes()),digest)
        resumed=launch("fixture_stopped",3,resume=True);continuous=launch("fixture_continuous",3)
        _,x=read_checkpoint(resumed,allow_fixture=True);_,y=read_checkpoint(continuous,allow_fixture=True)
        self.assertEqual((x["step"],x["targets"],x["sampler"]),(y["step"],y["targets"],y["sampler"]))
        self.assertEqual(x["step"],3)
        for key in x["adapter"]:self.assertTrue(torch.equal(x["adapter"][key],y["adapter"][key]),key)
        for key in x["optimizer"]["state"]:
            for k,v in x["optimizer"]["state"][key].items():
                other=y["optimizer"]["state"][key][k]
                self.assertTrue(torch.equal(v,other) if isinstance(v,torch.Tensor) else v==other)


if __name__=="__main__":unittest.main()
