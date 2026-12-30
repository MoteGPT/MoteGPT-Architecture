"""Synthetic exact seven-asset transfer/receipt and failure edge QA.
No production weights, user PC, GPU, benchmark or held-out read.
"""
import copy
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import asset_stage as a,doctor,preflight as p,release_stage as r
from .test_release import fixture_payload


def H(raw):return hashlib.sha256(raw).hexdigest()


def write(root,name,raw):
    path=root.joinpath(*name.split("/"));path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(raw if isinstance(raw,bytes) else json.dumps(raw).encode())
    return path


def tree(root):return {x.relative_to(root).as_posix():H(x.read_bytes()) for x in root.rglob("*") if x.is_file()}


def disk(_):return SimpleNamespace(free=10*1024**3)


class AssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.payload=fixture_payload()
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix="DO_NOT_USE_n19_assets_");self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).resolve();self.original=self.root/"original";self.original.mkdir();self.experiment=self.root/"experiment"
        self.release=H(self.payload[r.RELEASE_MANIFEST]);self.patch=H(self.payload[r.PATCH_MANIFEST])
        r.stage(self.experiment,self.payload,self.release,self.patch,original_root=self.original)
        tok=(p.ROOT/p.TOKENIZER_FILE).read_bytes();write(self.original,p.TOKENIZER_FILE,tok)
        base={"passes":2,"tokenizer":H(tok)};self.assets={}
        for key,name,cap in p.ORIGINALS:
            raw=("DO_NOT_USE original fake asset "+key+"\n").encode()*8
            self.assets[name]=raw;base[key]=H(raw);write(self.original,name,raw)
        night={"sha256":base["night"],"slot":1,"progress":{"step":227130}}
        self.assets[p.NIGHT_RECEIPT]=json.dumps(night).encode();write(self.original,p.NIGHT_RECEIPT,self.assets[p.NIGHT_RECEIPT])
        train=b'{"fixture":1}\n{"fixture":2}\n';self.assets[p.TRAIN_FILE]=train;write(self.original,p.TRAIN_FILE,train)
        manifest={"tokenizer":{"sha256":base["tokenizer"]},"outputs":{"train.jsonl":{"sha256":H(train),"examples":2},"val.jsonl":{"sha256":"0"*64},"test.jsonl":{"sha256":"1"*64}}}
        self.assets[p.TRAIN_MANIFEST]=json.dumps(manifest).encode();write(self.original,p.TRAIN_MANIFEST,self.assets[p.TRAIN_MANIFEST])
        for name in ("continuation_data/v2-sft/val.jsonl","continuation_data/v2-sft/test.jsonl","datasets/raw.txt",".win/Scripts/python.exe","runs/other.pt"):
            write(self.original,name,b"private fixture sentinel; never open")
        self.pins=p.Pins(base,H(train),2,"a"*64,1,"b"*64)
        self.now=datetime.fromisoformat("2026-12-24T08:45:00+03:00");self.deadline="2026-12-24T09:10:00+03:00"
    def args(self,**kw):
        out=dict(pins=self.pins,now=self.now,disk_probe=disk);out.update(kw);return out
    def plan(self,**kw):return a.plan(self.experiment,self.original,self.release,self.patch,self.deadline,**self.args(**kw))
    def transfer(self,plan,**kw):return a.transfer(self.experiment,self.original,self.release,self.patch,self.deadline,plan["plan_sha256"],**self.args(**kw))
    def assert_no_receipt(self):self.assertFalse((self.experiment/a.RECEIPT).exists())
    def first(self):return next(iter(a.specs(self.pins)))
    def test_dry_run_deterministic_exact_only_no_writes(self):
        before=tree(self.experiment);original=tree(self.original);opened=[];real=a.scan
        def scan(path,*args,**kw):
            if path.is_relative_to(self.original):opened.append(path.relative_to(self.original).as_posix())
            return real(path,*args,**kw)
        with patch.object(a,"scan",side_effect=scan):plan=self.plan()
        self.assertEqual(plan["state"],"READY_FOR_EXPLICIT_COPY")
        self.assertEqual(set(opened),set(self.assets)|{p.TOKENIZER_FILE});self.assertEqual(len(opened),8)
        self.assertEqual(plan["copy_bytes"],sum(map(len,self.assets.values())))
        self.assertEqual(plan["plan_sha256"],self.plan()["plan_sha256"])
        self.assertTrue(all(x["state"]=="absent" for x in plan["plan"]["targets"].values()))
        self.assertEqual(tree(self.experiment),before);self.assertEqual(tree(self.original),original);self.assert_no_receipt();self.assertFalse((self.experiment/"runs").exists())
    def test_copy_reuses_identical_verified_receipt_and_source_unchanged(self):
        first=self.first();write(self.experiment,first,self.assets[first]);original=tree(self.original);plan=self.plan()
        self.assertEqual(plan["plan"]["targets"][first]["state"],"identical")
        out=self.transfer(plan)
        self.assertEqual(out["state"],"ASSETS_VERIFIED_AND_RECEIPTED",out);self.assertEqual(len(out["published"]),6);self.assertEqual(out["already_identical"],[first])
        self.assertEqual(tree(self.original),original)
        for name,raw in self.assets.items():
            src=self.original/name;dst=self.experiment/name
            self.assertEqual(dst.read_bytes(),raw);self.assertEqual(dst.stat().st_nlink,1);self.assertNotEqual((src.stat().st_dev,src.stat().st_ino),(dst.stat().st_dev,dst.stat().st_ino))
        self.assertFalse((self.experiment/".win").exists());self.assertFalse((self.experiment/p.TRAIN_FILE.replace("train.jsonl","val.jsonl")).exists())
        binding=plan["plan"]["release"];opened=[];real=a.scan
        def scan(path,*args,**kw):opened.append(path);return real(path,*args,**kw)
        with patch.object(a,"scan",side_effect=scan):meta=a.verify_receipt(self.experiment,binding,pins=self.pins)
        self.assertEqual(set(opened),{self.experiment/p.NIGHT_RECEIPT,self.experiment/p.TRAIN_MANIFEST});self.assertEqual(meta["state"],"RECEIPT_CONSISTENT")
        complete=self.plan();self.assertEqual(complete["state"],"ALREADY_COMPLETE");before=tree(self.experiment)
        self.assertEqual(self.transfer(complete)["state"],"ALREADY_COMPLETE");self.assertEqual(tree(self.experiment),before)
        record=json.loads((self.experiment/a.RECEIPT).read_text());self.assertEqual(record["release"],binding);self.assertEqual(record["source_snapshot_sha256"],plan["plan"]["source_snapshot_sha256"])
    def test_changed_plan_source_receipt_target_blocks_before_write(self):
        plan=self.plan();before=tree(self.experiment)
        with self.assertRaisesRegex(ValueError,"plan changed"):self.transfer({"plan_sha256":"0"*64})
        path=self.original/p.TRAIN_MANIFEST;data=json.loads(path.read_text());data["unused_fixture_field"]=True;path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,"plan changed"):self.transfer(plan)
        self.assertEqual(tree(self.experiment),before);self.assert_no_receipt()
        current=self.plan();first=self.first();write(self.experiment,first,self.assets[first]);existing=tree(self.experiment)
        with self.assertRaisesRegex(ValueError,"plan changed"):self.transfer(current)
        self.assertEqual(tree(self.experiment),existing)
    def test_wrong_release_missing_tampered_receipts_and_train_refused(self):
        before=tree(self.experiment)
        with self.assertRaises(ValueError):a.plan(self.experiment,self.original,"f"*64,self.patch,self.deadline,**self.args())
        first=self.first();path=self.original/first;path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError,"SHA mismatch"):self.plan()
        path.write_bytes(self.assets[first]);path.unlink()
        with self.assertRaises(FileNotFoundError):self.plan()
        write(self.original,first,self.assets[first])
        for name,bad in ((p.NIGHT_RECEIPT,{"sha256":self.pins.base["night"],"slot":True,"progress":{"step":227130}}),(p.TRAIN_MANIFEST,{"tokenizer":{"sha256":self.pins.base["tokenizer"]},"outputs":{"train.jsonl":{"sha256":self.pins.train_sha,"examples":3}}})):
            write(self.original,name,bad)
            with self.assertRaises(ValueError):self.plan()
            write(self.original,name,self.assets[name])
        self.assertEqual(tree(self.experiment),before)
    def test_existing_partial_foreign_hardlink_preserved(self):
        first=self.first();target=write(self.experiment,first,b"partial foreign bytes")
        with self.assertRaises(ValueError):self.plan()
        self.assertEqual(target.read_bytes(),b"partial foreign bytes");target.unlink()
        try:target.hardlink_to(self.original/first)
        except OSError:self.skipTest("Fixture hardlinks unavailable")
        with self.assertRaises(ValueError):self.plan()
        self.assertEqual((self.original/first).read_bytes(),self.assets[first]);self.assertEqual(target.read_bytes(),self.assets[first]);self.assert_no_receipt()
    def test_source_link_nested_root_deadline_disk_stop(self):
        before=tree(self.experiment);first=self.first();path=self.original/first;raw=path.read_bytes();path.unlink();foreign=self.root/"foreign";foreign.write_bytes(raw)
        try:path.symlink_to(foreign)
        except OSError:self.skipTest("Fixture symlinks unavailable")
        with self.assertRaises(ValueError):self.plan()
        path.unlink();path.write_bytes(raw)
        with self.assertRaises(ValueError):a.plan(self.experiment,self.experiment,self.release,self.patch,self.deadline,**self.args())
        with self.assertRaises(ValueError):self.plan(now=datetime.fromisoformat("2026-12-24T08:39:00+03:00"))
        with self.assertRaises(ValueError):self.plan(disk_probe=lambda _:SimpleNamespace(free=1))
        marker=self.experiment/a.STOP;marker.write_bytes(b"stop")
        with self.assertRaises(a.Cancelled):self.plan()
        self.assertEqual(marker.read_bytes(),b"stop");marker.unlink()
        self.assertEqual(tree(self.experiment),before)
    def test_cancel_after_first_publication_resume_exact(self):
        initial=self.plan();actual=a._publish;stopped=False
        def wrapped(*args,**kw):
            nonlocal stopped
            out=actual(*args,**kw);stopped=True;return out
        with patch.object(a,"_publish",side_effect=wrapped):out=self.transfer(initial,stop_requested=lambda:stopped)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assertEqual(out["published"],[self.first()]);self.assert_no_receipt()
        self.assertEqual((self.experiment/self.first()).read_bytes(),self.assets[self.first()])
        resumed=self.plan();self.assertNotEqual(resumed["plan_sha256"],initial["plan_sha256"]);self.assertEqual(resumed["plan"]["targets"][self.first()]["state"],"identical")
        self.assertEqual(self.transfer(resumed)["state"],"ASSETS_VERIFIED_AND_RECEIPTED")
    def test_external_collision_unsupported_link_and_cleanup(self):
        initial=self.plan();real=os.link
        def collision(src,dst,*args,**kw):
            (self.experiment/self.first()).write_bytes(b"foreign collision");return real(src,dst,*args,**kw)
        with patch.object(a.os,"link",side_effect=collision):out=self.transfer(initial)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED")
        dest=self.experiment/self.first();self.assertEqual(dest.read_bytes(),b"foreign collision");self.assert_no_receipt();self.assertEqual(list(dest.parent.glob(".nexus-asset-*.pending")),[])
        dest.unlink();again=self.plan()
        with patch.object(a.os,"link",side_effect=OSError("unsupported exclusive link")):out=self.transfer(again)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assertFalse(dest.exists());self.assertEqual(list(dest.parent.glob(".nexus-asset-*.pending")),[])
    def test_anchored_directory_swap_does_not_create_foreign_asset(self):
        if os.name=="nt":self.skipTest("POSIX anchored fd race fixture")
        parent=(self.experiment/self.first()).parent;parent.mkdir(parents=True,exist_ok=True)
        moved=self.root/"moved-owned-dir";foreign=self.root/"foreign-dir";foreign.mkdir()
        sentinel=foreign/"sentinel";sentinel.write_bytes(b"foreign remains")
        real=os.open;swapped=False
        def swap(path,flags,*args,**kw):
            nonlocal swapped
            if not swapped and flags&os.O_CREAT and str(path).startswith(".nexus-asset-") and kw.get("dir_fd") is not None:
                swapped=True;parent.rename(moved);parent.symlink_to(foreign,target_is_directory=True)
            return real(path,flags,*args,**kw)
        initial=self.plan()
        with patch.object(a.os,"open",side_effect=swap):out=self.transfer(initial)
        self.assertTrue(swapped);self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assert_no_receipt()
        self.assertEqual(list(foreign.iterdir()),[sentinel]);self.assertEqual(sentinel.read_bytes(),b"foreign remains");self.assertEqual(list(moved.iterdir()),[])
        self.assertFalse((foreign/Path(self.first()).name).exists())
    @unittest.skipUnless(os.name=="nt","Actual Windows retained no-delete handle fixture")
    def test_windows_held_directory_refuses_rename(self):
        parent=self.root/"held";parent.mkdir();moved=self.root/"moved"
        with a._held_directory(parent):
            with self.assertRaises(OSError):parent.rename(moved)
        parent.rename(moved);self.assertTrue(moved.is_dir())
    def test_source_mutation_during_copy_refused(self):
        initial=self.plan();real=a.scan;first=self.first()
        def changed(path,*args,**kw):
            result=real(path,*args,**kw)
            if path==self.original/first and kw.get("sink") is not None:path.write_bytes(b"changed external source")
            return result
        with patch.object(a,"scan",side_effect=changed):out=self.transfer(initial)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assertFalse((self.experiment/first).exists());self.assert_no_receipt();self.assertEqual((self.original/first).read_bytes(),b"changed external source")
    def test_receipt_collision_preserved_all_exact_assets(self):
        initial=self.plan();real=os.link
        def collision(src,dst,*args,**kw):
            if Path(dst).name==a.RECEIPT:(self.experiment/a.RECEIPT).write_bytes(b"foreign receipt")
            return real(src,dst,*args,**kw)
        with patch.object(a.os,"link",side_effect=collision):out=self.transfer(initial)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assertEqual(len(out["published"]),7)
        self.assertEqual((self.experiment/a.RECEIPT).read_bytes(),b"foreign receipt")
        for name,raw in self.assets.items():self.assertEqual((self.experiment/name).read_bytes(),raw)
        with self.assertRaises(ValueError):self.plan()
    def test_doctor_conflicting_existing_receipt_blocks_before_preflight(self):
        path=self.experiment/a.RECEIPT;path.write_bytes(b"not a valid asset receipt")
        with patch.object(p,"inspect",side_effect=AssertionError("Must not plan a launch with conflicting receipt")):
            out=doctor.inspect(self.experiment,release_sha=self.release,patch_sha=self.patch,deadline=self.deadline,now=self.now)
        self.assertTrue(out["release"]["ok"]);self.assertEqual(out["asset_transfer"]["state"],"BLOCKED");self.assertIsNone(out["launch_plan"]);self.assertEqual(path.read_bytes(),b"not a valid asset receipt")
    def test_destination_change_after_receipt_publication_not_claimed_complete(self):
        initial=self.plan();real=a._publish;first=self.first()
        def changed(destination,*args,**kw):
            result=real(destination,*args,**kw)
            if destination.name==a.RECEIPT:(self.experiment/first).write_bytes(b"external changed target")
            return result
        with patch.object(a,"_publish",side_effect=changed):out=self.transfer(initial)
        self.assertEqual(out["state"],"CANCELLED_OR_BLOCKED_PARTIAL_PRESERVED");self.assertIsNone(out["receipt"]);self.assertEqual((self.experiment/first).read_bytes(),b"external changed target")
        self.assertTrue((self.experiment/a.RECEIPT).is_file())
        with self.assertRaises(ValueError):a.verify_receipt(self.experiment,initial["plan"]["release"],pins=self.pins)
    def test_receipt_mutation_or_moved_target_blocks_and_late_complete(self):
        initial=self.plan();actual=a._publish;stopped=False
        def wrapped(destination,*args,**kw):
            nonlocal stopped
            out=actual(destination,*args,**kw)
            if destination.name==a.RECEIPT:stopped=True
            return out
        with patch.object(a,"_publish",side_effect=wrapped):out=self.transfer(initial,stop_requested=lambda:stopped)
        self.assertEqual(out["state"],"ASSETS_VERIFIED_AND_RECEIPTED")
        receipt=self.experiment/a.RECEIPT;raw=receipt.read_bytes();body=json.loads(raw);body["release"]["release_manifest_sha256"]="0"*64;body["sha256"]=a.digest({k:v for k,v in body.items() if k!="sha256"});receipt.write_text(json.dumps(body))
        with self.assertRaises(ValueError):a.verify_receipt(self.experiment,initial["plan"]["release"],pins=self.pins)
        receipt.write_bytes(raw)
        first=self.first();dst=self.experiment/first;dst.unlink();dst.write_bytes(self.assets[first])
        with self.assertRaisesRegex(ValueError,"identity changed"):a.verify_receipt(self.experiment,initial["plan"]["release"],pins=self.pins)


if __name__=="__main__":unittest.main()
