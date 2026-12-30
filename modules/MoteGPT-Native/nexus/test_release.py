"""Synthetic filesystem/manifest/runtime correctness. No real weights or CUDA."""
import copy
from datetime import datetime
import hashlib
import importlib.machinery
import io
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

from . import doctor,preflight as p,release_stage as r,runtime_guard as g
from .test_preflight import Fixture,fake_resources


def encoded(obj):return (json.dumps(obj,ensure_ascii=False,indent=2)+"\n").encode()


def fixture_payload():
    source=(p.ROOT/r.ORIGINAL_MANIFEST).read_bytes();original=r.json_object(source)
    patch_files={};payload={}
    for name,value in original.items():
        if not name.startswith(r.PREFIXES):
            data=(p.ROOT/name).read_bytes();assert r.digest(data)==value
            payload[name]=data
    for folder in ("nexus","nexus_state"):
        for path in sorted((p.ROOT/folder).iterdir()):
            if path.is_file() and path.suffix in (".py",".md"):
                name=path.relative_to(p.ROOT).as_posix();raw=path.read_bytes()
                patch_files[name]={"before":original.get(name),"after":r.digest(raw)};payload[name]=raw
    patch=encoded({"schema":"nexus-patch-v1","revision":"N19","source_archive_sha256":r.ORIGINAL_ZIP_SHA,"allowed_patch_prefixes":list(r.PREFIXES),"files":patch_files})
    payload.update({r.ORIGINAL_MANIFEST:source,r.PATCH_MANIFEST:patch})
    release={"schema":r.SCHEMA,"revision":"N19","original_archive_sha256":r.ORIGINAL_ZIP_SHA,"original_manifest_sha256":r.ORIGINAL_MANIFEST_SHA,"patch_archive_sha256":"a"*64,"patch_manifest_sha256":r.digest(patch),"stable_source_files":270,"patched_source_files":len(patch_files),"files":{n:r.digest(b) for n,b in payload.items()}}
    payload[r.RELEASE_MANIFEST]=encoded(release)
    return payload


def archive(path,payload,extra=None):
    with zipfile.ZipFile(path,"w",zipfile.ZIP_DEFLATED) as z:
        for name,raw in sorted(payload.items()):z.writestr(name,raw)
        if extra is not None:z.writestr(*extra)
    return r.digest(path.read_bytes())


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.payload=fixture_payload()
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n18_release_");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();self.path=self.root/"source.zip";self.original=self.root/"original";self.original.mkdir()
        self.release=r.digest(self.payload[r.RELEASE_MANIFEST]);self.patch=r.digest(self.payload[r.PATCH_MANIFEST]);self.zip=archive(self.path,self.payload)
    def test_exact_archive_then_exclusive_stage_and_doctor_source_only(self):
        meta,payload=r.archive_bytes(self.path,self.zip,self.release,self.patch)
        self.assertEqual(payload,self.payload);self.assertEqual(meta["stable_source_files"],270)
        dest=self.root/"new-experiment";self.assertFalse(dest.exists())
        receipt=r.stage(dest,payload,self.release,self.patch,original_root=self.original)
        self.assertEqual(receipt["verified_members"],len(payload));self.assertTrue(receipt["exact_source_only_tree"])
        self.assertEqual({x.relative_to(dest).as_posix() for x in dest.rglob("*") if x.is_file()},set(payload))
        with patch.object(p,"inspect",side_effect=AssertionError("Source-only should never inspect runtime/data")):
            report=doctor.inspect(dest,release_sha=self.release,patch_sha=self.patch,deadline="2026-12-24T09:00:00+03:00",source_only=True,now=datetime.fromisoformat("2026-12-24T04:50:00+03:00"))
        self.assertEqual(report["state"],"SOURCE_ONLY_VERIFIED");self.assertIsNone(report["launch_plan"])
        self.assertFalse((dest/"runs").exists());self.assertFalse((dest/".win").exists())
        with self.assertRaises((ValueError,FileExistsError)):r.stage(dest,payload,self.release,self.patch,original_root=self.original)
        self.assertEqual((dest/r.RELEASE_MANIFEST).read_bytes(),payload[r.RELEASE_MANIFEST])
        self.assertEqual((dest/"v3/__init__.py").read_bytes(),b"")
        self.assertEqual((dest/"v3/research/__init__.py").read_bytes(),b"")
        with self.assertRaisesRegex(ValueError,"sibling"):r.stage(self.original/"nested",payload,self.release,self.patch,original_root=self.original)
        self.assertFalse((self.original/"nested").exists())
    def test_bytes_manifest_provenance_and_unexpected_member_refused_before_stage(self):
        for expected in (("0"*64,self.release,self.patch),(self.zip,"0"*64,self.patch),(self.zip,self.release,"0"*64)):
            with self.assertRaises(ValueError):r.archive_bytes(self.path,*expected)
        changed=dict(self.payload);changed["nexus/train.py"]+=b"\n# fixture mutation"
        z=archive(self.path,changed)
        with self.assertRaisesRegex(ValueError,"member SHA"):r.archive_bytes(self.path,z,self.release,self.patch)
        changed=dict(self.payload);prior=r.json_object(changed[r.PATCH_MANIFEST]);prior["files"]["nexus/train.py"]["before"]="0"*64
        changed[r.PATCH_MANIFEST]=encoded(prior);new_patch=r.digest(changed[r.PATCH_MANIFEST]);meta=r.json_object(changed[r.RELEASE_MANIFEST]);meta["patch_manifest_sha256"]=new_patch;meta["files"][r.PATCH_MANIFEST]=new_patch;changed[r.RELEASE_MANIFEST]=encoded(meta)
        z=archive(self.path,changed)
        with self.assertRaisesRegex(ValueError,"before/after"):r.archive_bytes(self.path,z,r.digest(changed[r.RELEASE_MANIFEST]),new_patch)
        for name in ("../escape.py","NEXUS/train.py","unlisted.py","runs/source.pt","nexus/CON.py"):
            z=archive(self.path,self.payload,(name,b"fixture"))
            with self.assertRaises(ValueError):r.archive_bytes(self.path,z,self.release,self.patch)
        link=zipfile.ZipInfo("link.py");link.create_system=3;link.external_attr=(stat.S_IFLNK|0o777)<<16
        z=archive(self.path,self.payload,(link,b"bad target"))
        with self.assertRaises(ValueError):r.archive_bytes(self.path,z,self.release,self.patch)
        with self.assertRaises(ValueError):r.stage(self.root/"unsafe",{**self.payload,"../escape.py":b"x"},self.release,self.patch,original_root=self.original)
        self.assertFalse((self.root/"unsafe").exists());self.assertFalse((self.root/"escape.py").exists())
    def test_tampered_source_or_unlisted_stage_blocks_before_runtime_probe(self):
        dest=self.root/"new";r.stage(dest,self.payload,self.release,self.patch,original_root=self.original)
        extra=dest/"unknown";extra.mkdir();sentinel=extra/"private.txt";sentinel.write_text("never open this",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"unlisted"):r.verify_directory(dest,self.release,self.patch,source_only=True)
        self.assertTrue(sentinel.exists())
        # Installed experiment can contain extra run/data directories; no recursion.
        self.assertFalse(r.verify_directory(dest,self.release,self.patch)["exact_source_only_tree"])
        pth=dest/"model.py";pth.write_bytes(b"corrupt")
        with patch.object(p,"inspect",side_effect=AssertionError("No resource or data probe on damaged source")):
            report=doctor.inspect(dest,release_sha=self.release,patch_sha=self.patch,deadline="2026-12-24T09:00:00+03:00",now=datetime.fromisoformat("2026-12-24T08:50:00+03:00"))
        self.assertEqual(report["state"],"BLOCKED");self.assertFalse(report["release"]["ok"]);self.assertIsNone(report["launch_plan"])
    def test_source_link_deadline_and_deep_json_refused(self):
        dest=self.root/"new";r.stage(dest,self.payload,self.release,self.patch,original_root=self.original)
        path=dest/"model.py";path.unlink()
        original=self.root/"model.py";original.write_bytes(self.payload["model.py"])
        try:path.hardlink_to(original)
        except OSError:self.skipTest("Hardlinks unavailable on fixture FS")
        with self.assertRaises(ValueError):r.verify_directory(dest,self.release,self.patch)
        with self.assertRaises(TimeoutError):r.verify_directory(dest,self.release,self.patch,stop=lambda:True)
        for raw in (b'{"a":1,"a":2}',b'['*20000+b']'*20000,b'{"v":NaN}'):
            with self.assertRaises(ValueError):r.json_object(raw)
    def test_analytical_facts_against_actual_meta_architecture(self):
        from . import head,portable,rank_profile as rp
        import torch
        f=doctor.facts();params=f["parameters"];storage=f["storage_bytes"]
        with torch.device("meta"):
            model=portable.template(dict(vocab_size=30003,d_model=768,n_layer=14,n_head=12,n_kv_head=2,head_dim=64,d_ff=5120,max_seq_len=2048,smear=True,tie_embeddings=True));h=head.NexusHead();status=head.NexusHead(copy_policy="source",answerability=True)
        self.assertEqual(sum(x.numel() for x in h.parameters()),params["nexus_head"])
        # Preserve parameter estimate against actual exact production geometry.
        self.assertEqual(sum(x.numel() for x in model.parameters()),params["pilot20_full"])
        self.assertEqual(sum(x.numel() for x in model.base.parameters()),params["pilot20_backbone"])
        self.assertEqual(sum(x.numel() for x in status.parameters())-sum(x.numel() for x in h.parameters()),params["optional_status_head"])
        rank=rp.expected_manifest(rp.BALANCED,"lora",8,16.,"all",14)
        self.assertEqual(rank["trainable_params"],params["balanced_all_all14_factors"])
        self.assertEqual(rank["uniform_trainable_params"],params["uniform_all_rank8_all14_factors"])
        self.assertEqual(params["nexus_total"],159217702)
        self.assertEqual(params["optional_status_head"],2319)
        self.assertEqual((params["uniform_all_rank8_all14_factors"],params["balanced_all_all14_factors"]),(1863680,1870848))
        self.assertEqual(storage["heavy_weights"],129368064)
        self.assertEqual(storage["tied_fp32"],92169216)
        self.assertEqual(f["geometry"]["max_bank_transitions"],16383)
        self.assertEqual(storage["logical_bank_key_value_bf16_only"],16*1024**2-1024)
        self.assertEqual(storage["logical_bank_key_value_fp32_only"],32*1024**2-2048)


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n18_runtime_");self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name).resolve();self.experiment=root/"experiment";self.original=root/"original";self.home=root/"base-python"
        self.experiment.mkdir();self.original.mkdir();self.home.mkdir()
        self.env=self.original/".win";self.site=self.env/"Lib"/"site-packages";self.site.mkdir(parents=True)
        (self.env/"Scripts").mkdir();self.exe=self.env/"Scripts"/"python.exe";self.exe.write_bytes(b"fixture")
        (self.home/"python.exe").write_bytes(b"fixture");(self.home/"DLLs").mkdir();(self.home/"Lib").mkdir()
        self.cfg=self.env/"pyvenv.cfg";self.cfg.write_text(f"home = {self.home}\ninclude-system-site-packages = false\nversion = 3.11.9\n",encoding="utf-8")
        self.specs={}
        for name in g.VERSIONS:
            path=self.site/name/"__init__.py";path.parent.mkdir();path.write_bytes(b"# fixture")
            self.specs[name]=SimpleNamespace(origin=str(path),submodule_search_locations=[str(path.parent)])
        for name in ("nexus","nexus_state","v25","v2"):
            folder=self.experiment/name;folder.mkdir()
            self.specs[name]=SimpleNamespace(origin=None if name=="v2" else str(folder/"__init__.py"),submodule_search_locations=[str(folder)])
            if name!="v2":(folder/"__init__.py").write_bytes(b"# fixture")
        for name in ("checkpoint_contract","model","kernels100"):
            path=self.experiment/(name+".py");path.write_bytes(b"# fixture");self.specs[name]=SimpleNamespace(origin=str(path),submodule_search_locations=None)
        self.system=SimpleNamespace(platform="win32",executable=str(self.exe),prefix=str(self.env),exec_prefix=str(self.env),base_prefix=str(self.home),base_exec_prefix=str(self.home),_base_executable=str(self.home/"python.exe"),version_info=(3,11,9),maxsize=2**63-1,flags=SimpleNamespace(dont_write_bytecode=True,ignore_environment=True,no_user_site=True,utf8_mode=True),pycache_prefix=str(self.experiment/"unused-cache"),path=[str(self.experiment),str(self.home/"python311.zip"),str(self.home/"DLLs"),str(self.home/"Lib"),str(self.home),str(self.env),str(self.site)],modules={})
    def run_guard(self,**kw):
        options=dict(system=self.system,cwd=self.experiment,find_spec=lambda n,paths:self.specs.get(n),distribution=lambda n:SimpleNamespace(version=g.VERSIONS[n],locate_file=lambda _:self.site));options.update(kw)
        return g.validate(self.experiment,self.original,**options)
    def test_valid_explicit_original_layout_and_origins(self):
        out=self.run_guard();self.assertEqual(out["runtime_mode"],"external-original-win");self.assertEqual(out["interpreter"],str(self.exe));self.assertEqual(out["working_directory"],str(self.experiment));self.assertEqual(out["pinned_package_versions"],g.VERSIONS)
        self.assertFalse(Path(self.system.pycache_prefix).exists())
    def test_wrong_interpreter_flags_paths_or_versions_rejected(self):
        for field,bad in (("executable",str(self.home/"python.exe")),("prefix",str(self.experiment)),("platform","linux"),("version_info",(3,12,0)),("maxsize",2**31-1),("base_prefix",str(self.original)),("pycache_prefix",str(self.original/"cache"))):
            saved=getattr(self.system,field);setattr(self.system,field,bad)
            with self.assertRaises(ValueError):self.run_guard()
            setattr(self.system,field,saved)
        self.system.flags.utf8_mode=False
        with self.assertRaises(ValueError):self.run_guard()
        self.system.flags.utf8_mode=True
        self.system.path.append(str(self.original))
        with self.assertRaisesRegex(ValueError,"search path"):self.run_guard()
        self.system.path.pop()
        self.system.path.append(str(self.home/"Lib"/"site-packages"))
        with self.assertRaisesRegex(ValueError,"search path"):self.run_guard()
        self.system.path.pop()
        with self.assertRaises(ValueError):self.run_guard(cwd=self.original)
        with self.assertRaises(ValueError):self.run_guard(distribution=lambda n:SimpleNamespace(version="0",locate_file=lambda _:self.site))
        self.assertEqual(self.run_guard()["runtime_mode"],"external-original-win")
    def test_cfg_shadow_and_preloaded_origin_rejected(self):
        saved=self.cfg.read_text();self.cfg.write_text(saved.replace("false","true"))
        with self.assertRaisesRegex(ValueError,"system site"):self.run_guard()
        self.cfg.write_text(saved+"home = another\n")
        with self.assertRaises(ValueError):self.run_guard()
        self.cfg.write_text(saved)
        old=self.specs["torch"];self.specs["torch"]=SimpleNamespace(origin=str(self.experiment/"torch.py"),submodule_search_locations=[])
        with self.assertRaisesRegex(ValueError,"shadowed"):self.run_guard()
        self.specs["torch"]=old
        self.system.modules["torch"]=SimpleNamespace(__file__=str(self.experiment/"torch.py"),__name__="torch")
        with self.assertRaisesRegex(ValueError,"verified origin"):self.run_guard()
        self.system.modules.clear()
        self.specs["v2"]=SimpleNamespace(origin=str(self.site/"v2/__init__.py"),submodule_search_locations=[str(self.site/"v2")])
        with self.assertRaisesRegex(ValueError,"namespace"):self.run_guard()
    def test_external_preflight_block_or_direct_argv_distinct_cwd(self):
        f=Fixture(self.experiment)
        def ready(root,device,vram,*,runtime_root):
            self.assertEqual(runtime_root,self.original)
            return {**fake_resources(root,device,vram),"runtime_mode":"external-original-win","runtime_root":str(runtime_root),"interpreter":str(self.exe)}
        good=f.report(runtime_root=self.original,resource_probe=ready)
        self.assertEqual(good["selected_state"],"READY_FOR_FUNCTIONAL_SMOKE_ONLY");self.assertEqual(good["commands"]["working_directory"],str(self.experiment));self.assertEqual(good["commands"]["python_argv_prefix"][0],str(self.exe));self.assertIsNone(good["commands"]["legacy_launcher_unchanged"])
        def bad(root,device,vram,*,runtime_root):return {**ready(root,device,vram,runtime_root=runtime_root),"launcher_interpreter_matches":False,"runtime_error":"wrong environment"}
        blocked=f.report(runtime_root=self.original,resource_probe=bad)
        self.assertEqual(blocked["selected_state"],"BLOCKED");self.assertIsNone(blocked["commands"]["python_argv_prefix"])
        invalid=f.report(runtime_root=self.original,resource_probe=lambda root,device,vram,**kw:fake_resources(root,device,vram))
        self.assertEqual(invalid["selected_state"],"BLOCKED")
    def test_asset_hardlink_rejected_without_overwrite(self):
        f=Fixture(self.experiment)
        weight=self.experiment/p.ORIGINALS[0][1];raw=weight.read_bytes()
        outside=self.original/"source-weight-fixture.pt";outside.write_bytes(raw);weight.unlink()
        try:weight.hardlink_to(outside)
        except OSError:self.skipTest("Fixture hardlinks unavailable")
        result=f.report()
        self.assertFalse(result["checks"]["original"]["ok"]);self.assertEqual(result["selected_state"],"BLOCKED")
        self.assertEqual(outside.read_bytes(),raw);self.assertEqual(weight.read_bytes(),raw)
    def test_real_nonwindows_external_probe_refuses_before_import(self):
        if sys.platform=="win32":self.skipTest("Non-Windows actual runtime refusal")
        (self.original/"requirements-win.lock").write_bytes((p.ROOT/"requirements-win.lock").read_bytes())
        out=p.probe_resources(self.experiment,"cpu",6144,runtime_root=self.original)
        self.assertIn("runtime_error",out);self.assertNotIn("torch",out);self.assertNotIn("psutil",out)


if __name__=="__main__":unittest.main()
