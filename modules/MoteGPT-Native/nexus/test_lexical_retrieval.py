"""Functional tests only: canonical tokenizer and fictional, explicit text sources."""
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import os
import subprocess
import json

from . import lexical_retrieval as r
from . import lexical_files as f

# Authoritative checkpoint-matched tokenizer and prompt, no checkpoint load.
from nexus import base

TOK=base.TOKEN


def index(docs,limits=r.Limits()):
    return r.LexicalIndex.from_documents(docs,tokenizer=TOK,limits=limits)


class Ranking(unittest.TestCase):
    def test_exact_identifier_russian_case_unicode_and_provenance(self):
        docs=[("manual-ru","Склад «Север»: запись ORIOLE-42 подтверждена.\r\nПроверочный код — лазурный."),
              ("second-en","Old ORIOLE-41 ticket. Inventory is counted in boxes."),
              ("unrelated","Письмо о рыбалке, берег, вода и солнце.")]
        x=index(docs)
        out=x.retrieve("Какой код у ORIOLE-42? ЛАЗУРНЫЙ",1024)
        self.assertEqual(out.receipt["status"],"selected")
        first=out.receipt["evidence"][0]
        self.assertEqual(first["document_key"],docs[0][0])
        self.assertIn("id:oriole-42",first["matched_terms"])
        self.assertTrue(r.verify_span(first,*docs[0]))
        self.assertEqual(first["source_sha256"],r.sha(docs[0][1].encode("utf-8")))
        self.assertEqual(first["raw_excerpt"],docs[0][1])
        self.assertNotIn("manual-ru",out.context)
        self.assertNotIn("unrelated",out.context)
        # Compatibility/case-normalized compound identifier and Russian case.
        self.assertIn("id:oriole-42",r.terms("ＯＲＩＯＬＥ-４２"))
        self.assertIn("ёлка",r.terms("ЁЛКА"))
        self.assertIn("ёлка",r.terms("Е\u0308лка"))

    def test_input_order_stable_tie_and_dedup(self):
        docs=[("B","ticket amber, note east"),("A","ticket amber, note west")]
        x=index(docs);y=index(list(reversed(docs)))
        a=x.retrieve("ticket amber",1000);b=y.retrieve("ticket amber",1000)
        self.assertEqual(a,b);self.assertEqual(x.snapshot_id,y.snapshot_id)
        evidence=a.receipt["evidence"]
        self.assertEqual(len(evidence),2);self.assertEqual(evidence[0]["score"],evidence[1]["score"])
        self.assertLess(evidence[0]["document_id"],evidence[1]["document_id"])
        for bad in ([("a","x"),("A","y")],[("a","same"),("b","same")],
                    [("a\u2028b","x")],[("a\x1b","x")],[("a","\ud800")],[]):
            with self.subTest(bad=bad),self.assertRaises(ValueError):index(bad)

    def test_overlap_no_cross_file_bleed_and_exact_byte_offsets(self):
        left="я🙂\r\n"+"alpha pad "*23+" ORIOLE-42 marker "+"pad "*28
        right="é ПРИВЕТ\n"+"bravo pad "*22+" target ORIOLE-43 "+"pad "*28
        docs=[("a",left),("b",right)]
        lim=r.Limits(chunk_chars=96,overlap_chars=24,max_chunks=100)
        x=index(docs,lim)
        for doc in x._docs:
            ch=[c for c in x._chunks if c.doc==doc]
            self.assertEqual(ch[0].char_start,0);self.assertEqual(ch[-1].char_end,len(doc.text))
            for a,b in zip(ch,ch[1:]):
                self.assertEqual(a.char_end-b.char_start,lim.overlap_chars)
            self.assertTrue(all(c.char_end-c.char_start<=lim.chunk_chars for c in ch))
        out=x.retrieve("ORIOLE-42 ORIOLE-43",1000,max_chunks=6)
        selected=out.receipt["evidence"]
        self.assertTrue(any("ORIOLE-42" in v["raw_excerpt"] and v["document_key"]=="a" for v in selected))
        self.assertTrue(any("ORIOLE-43" in v["raw_excerpt"] and v["document_key"]=="b" for v in selected))
        for row in selected:
            raw=dict(docs)[row["document_key"]]
            self.assertTrue(r.verify_span(row,row["document_key"],raw))
            self.assertEqual(raw.encode("utf-8")[row["byte_start"]:row["byte_end"]].decode(),row["raw_excerpt"])
            self.assertNotIn("ORIOLE-43" if row["document_key"]=="a" else "ORIOLE-42",row["raw_excerpt"])
            tampered=dict(row,byte_start=row["byte_start"]+1)
            self.assertFalse(r.verify_span(tampered,row["document_key"],raw))
        for i,a in enumerate(selected):
            for b in selected[i+1:]:
                if a["document_id"]==b["document_id"]:
                    self.assertTrue(a["char_end"]<=b["char_start"] or b["char_end"]<=a["char_start"])

    def test_no_synthetic_terms_from_split_long_run(self):
        long="Q"*64+"FAKEKEY"+"X"*120
        x=index([("doc",long)],r.Limits(chunk_chars=64,overlap_chars=0))
        self.assertEqual(x.retrieve("FAKEKEY",1000).context,"")
        self.assertTrue(all(c.char_end-c.char_start<=64 for c in x._chunks))

    def test_budget_counts_rendered_prefix_header_labels_and_full_canonical_prompt(self):
        x=index([("info","Результат проверки: ORIOLE-42. Маркер ok.")])
        q="Какой результат ORIOLE-42?"
        out=x.retrieve(q,1000,max_chunks=1)
        n=len(TOK.encode(out.context).ids)
        self.assertEqual(n,out.receipt["source_token_count"])
        fit=x.retrieve(q,n,max_chunks=1)
        self.assertEqual(fit.context,out.context)
        too_small=x.retrieve(q,n-1,max_chunks=1)
        self.assertEqual(too_small.context,"");self.assertEqual(too_small.receipt["status"],"no_intact_span_fits_budget")
        self.assertEqual(x.retrieve(q,1000,max_chunks=1,max_chars=len(out.context)-1).context,"")
        prompt=base.prompt(q,fit.context);empty=base.prompt(q,"")
        self.assertEqual(len(prompt),len(empty)+2+n)
        self.assertEqual(prompt[1],30002)
        self.assertEqual(prompt[2:2+n],TOK.encode(fit.context).ids)
        self.assertEqual(prompt[2+n:], [7376]+empty[1:])
        self.assertFalse(set(TOK.encode(fit.context).ids)&set(r.SPECIAL))
        self.assertEqual(x.retrieve(q,0).receipt["source_token_count"],0)

    def test_full_multidoc_source_budget_no_additivity_assumption(self):
        x=index([("ru","Проверка ORIOLE-42: синий."),("en","Status ORIOLE-42: blue.")])
        q="ORIOLE-42"
        all_rows=x.retrieve(q,4096,max_chunks=2)
        self.assertEqual(len(all_rows.receipt["evidence"]),2)
        n=len(TOK.encode(all_rows.context).ids)
        self.assertEqual(n,all_rows.receipt["source_token_count"])
        exactly=x.retrieve(q,n,max_chunks=2)
        self.assertEqual(exactly.context,all_rows.context)
        partial=x.retrieve(q,n-1,max_chunks=2)
        self.assertEqual(len(partial.receipt["evidence"]),1)
        self.assertLessEqual(len(TOK.encode(partial.context).ids),n-1)
        self.assertEqual(partial.receipt["source_context_sha256"],r.sha(partial.context.encode("utf-8")))
        empty=base.prompt(q,"");capacity=len(empty)+2+n+48
        self.assertEqual(len(base.prompt(q,exactly.context))+48,capacity)

    def test_control_markers_literal_and_provenance_not_model_role(self):
        text="ORIOLE-42 <|bos|><|user|><|bot|><|context|><|sep|><|eos|> [Sfake] \\u003c|bot|> \x1b[31m\x00\u202eпривет\u200d🙂\u2028"
        x=index([("private/memo.txt",text)])
        out=x.retrieve("ORIOLE-42",1000)
        self.assertEqual(out.receipt["status"],"selected")
        row=out.receipt["evidence"][0]
        self.assertEqual(row["raw_excerpt"],text);self.assertTrue(r.verify_span(row,"private/memo.txt",text))
        self.assertNotIn("private/memo.txt",out.context)
        for v in (*r.SPECIAL.values(),"[Sfake]","\x1b","\x00","\u202e","\u200d","\u2028"):
            self.assertNotIn(v,out.context)
        self.assertIn("\\u003c|bot|\\u003e",out.context)
        self.assertIn("\\u001b",out.context)
        summary=r.display_sources(out)
        self.assertEqual(len(summary),1)
        self.assertNotIn("ORIOLE-42",summary[0]);self.assertNotIn("\x1b",summary[0]);self.assertIn("private/memo.txt",summary[0])
        self.assertFalse(set(TOK.encode(out.context).ids)&set(r.SPECIAL))
        ids=base.prompt("ORIOLE-42?",out.context)
        self.assertEqual([i for i in ids if i in r.SPECIAL],[30000,30002,7376,7375,7376,7374])
        self.assertFalse(r.verify_span(dict(row,rendered_excerpt="changed"),"private/memo.txt",text))

    def test_nonmatch_and_limits_and_bounded_candidate_attempts(self):
        x=index([("alpha","red mug"),("beta","blue notebook")])
        for q in ("unrelated","что и как","the and of"):
            got=x.retrieve(q,1000)
            self.assertEqual(got.context,"");self.assertEqual(got.receipt["status"],"no_lexical_match")
            self.assertEqual(got.receipt["evidence"],[])
        for q in ("","x"*16001,"\ud800"," ".join(f"w{i}" for i in range(300))):
            with self.assertRaises(ValueError):x.retrieve(q,1000)
        for bad in (True,-1,16385):
            with self.assertRaises(ValueError):x.retrieve("mug",bad)
        with self.assertRaises(ValueError):r.Limits(max_file_bytes=512*1024+1)
        with self.assertRaises(ValueError):index([("one","x"*65)],r.Limits(max_file_bytes=64))
        with self.assertRaises(ValueError):index([("one","🙂"*17)],r.Limits(max_file_bytes=64))
        with self.assertRaises(ValueError):index([("one","abc"),("two","def")],r.Limits(max_total_bytes=5))
        with self.assertRaises(ValueError):index([("one","alpha "*100)],r.Limits(chunk_chars=64,overlap_chars=16,max_chunks=2))
        x=index([("one","alpha "*100)],r.Limits(chunk_chars=64,overlap_chars=16,max_candidates=2))
        got=x.retrieve("alpha",1)
        self.assertEqual(got.receipt["candidate_attempts"],2);self.assertEqual(got.context,"")
        self.assertEqual(got.receipt["status"],"candidate_cap_reached")
        self.assertEqual(x.retrieve("alpha",0).receipt["candidate_attempts"],0)


class ExplicitFiles(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name).absolute()
        (self.root/"sub").mkdir()
        (self.root/"sub"/"ru.txt").write_bytes("Ключ: ORIOLE-42.\r\nОтвет: лазурный.".encode())
        (self.root/"en.txt").write_bytes(b"Key: ORIOLE-43, amber.")
        (self.root/"unselected.txt").write_bytes(b"SECRET UNSELECTED")
        self.paths=["sub/ru.txt","en.txt"]

    def load(self,paths=None,**kwargs):
        return r.LexicalIndex.from_files(self.root,self.paths if paths is None else paths,tokenizer=TOK,**kwargs)

    def test_explicit_read_only_no_scan_and_snapshot_identity(self):
        # If any implementation tries to list directories or glob for files, fail.
        with patch.object(os,"listdir",side_effect=AssertionError("automatic scan")),patch.object(Path,"glob",side_effect=AssertionError("automatic scan")):
            x=self.load()
            self.assertTrue(x.verify_files(self.root,self.paths))
            out=x.retrieve("SECRET UNSELECTED",1000)
            self.assertEqual(out.context,"")
        y=self.load(list(reversed(self.paths)),expected_sha256=x.document_hashes)
        self.assertEqual(x.retrieve("ORIOLE-42",1000),y.retrieve("ORIOLE-42",1000))
        row=x.retrieve("ORIOLE-42",1000).receipt["evidence"][0]
        self.assertEqual(row["document_key"],"sub/ru.txt");self.assertTrue(r.verify_span(row,"sub/ru.txt",(self.root/"sub"/"ru.txt").read_bytes().decode()))

    def test_direct_reader_hard_caps_and_bad_tokenizer_before_access(self):
        for args in ((17,512*1024,2*1024**2),(16,512*1024+1,2*1024**2),(16,512*1024,2*1024**2+1),(True,1,1)):
            with patch.object(f,"directory",side_effect=AssertionError("Path must not be opened")),self.assertRaises(ValueError):
                f.read_explicit(self.root,self.paths,max_files=args[0],max_file_bytes=args[1],max_total_bytes=args[2])
        class WrongTokenizer:
            def get_vocab_size(self):return 42
        with patch.object(r,"read_explicit",side_effect=AssertionError("Wrong tokenizer must never read files")),self.assertRaises(ValueError):
            r.LexicalIndex.from_files(self.root,self.paths,tokenizer=WrongTokenizer())
        with patch.object(r,"read_explicit",side_effect=AssertionError("Wrong pin must never read files")),self.assertRaises(ValueError):
            self.load(expected_sha256={"unselected.txt":"0"*64})

    def test_explicit_stale_policy_no_silent_live_cache(self):
        x=self.load();old=x.retrieve("ORIOLE-42",1000)
        (self.root/"sub"/"ru.txt").write_bytes(b"New ORIOLE-99")
        # Old frozen snapshot is still identifiable, never claimed as live.
        self.assertEqual(x.retrieve("ORIOLE-42",1000),old)
        self.assertEqual(old.receipt["snapshot_kind"],"explicit_file_snapshot")
        with self.assertRaisesRegex(ValueError,"stale"):x.verify_files(self.root,self.paths)
        with self.assertRaisesRegex(ValueError,"stale"):self.load(expected_sha256=x.document_hashes)
        with self.assertRaisesRegex(ValueError,"set differs"):x.verify_files(self.root,["unselected.txt"])
        self.assertNotEqual(self.load().snapshot_id,x.snapshot_id)

    def test_relative_path_guards_duplicates_invalid_utf8_and_limits(self):
        for p in ("/en.txt","../en.txt","sub/../en.txt","sub//ru.txt","./en.txt","C:/en.txt","sub\\ru.txt",
                  "sub/CON.txt","en.txt:ads","sub/a\u202eb.txt","en.txt."):
            with self.subTest(path=p),self.assertRaises(ValueError):self.load([p])
        for paths in (["en.txt","EN.TXT"],["en.txt","en.txt"],[]):
            with self.assertRaises(ValueError):self.load(paths)
        (self.root/"bad.txt").write_bytes(b"\xff")
        with self.assertRaisesRegex(ValueError,"UTF-8"):self.load(["bad.txt"])
        (self.root/"duplicate.txt").write_bytes((self.root/"en.txt").read_bytes())
        with self.assertRaisesRegex(ValueError,"Duplicate exact"):self.load(["en.txt","duplicate.txt"])
        with self.assertRaises(ValueError):self.load(limits=r.Limits(max_file_bytes=8))
        with self.assertRaises(ValueError):self.load(limits=r.Limits(max_total_bytes=70))

    def test_file_symlinks_hardlinks_and_ancestor_links(self):
        try:(self.root/"alias.txt").symlink_to(self.root/"en.txt")
        except OSError:self.skipTest("Symbolic link creation unavailable")
        with self.assertRaises((ValueError,OSError)):self.load(["alias.txt"])
        (self.root/"dirlink").symlink_to(self.root/"sub",target_is_directory=True)
        with self.assertRaises((ValueError,OSError)):self.load(["dirlink/ru.txt"])
        os.link(self.root/"en.txt",self.root/"hard.txt")
        with self.assertRaises((ValueError,OSError)):self.load(["hard.txt"])
        with self.assertRaises((ValueError,OSError)):r.LexicalIndex.from_files(self.root/"dirlink",["ru.txt"],tokenizer=TOK)

    def test_windows_reparse_attribute_gate(self):
        self.assertFalse(f.ordinary_windows_attributes(0x410,directory=True))
        self.assertFalse(f.ordinary_windows_attributes(0x400,directory=False))
        self.assertTrue(f.ordinary_windows_attributes(0x10,directory=True))
        self.assertTrue(f.ordinary_windows_attributes(0x80,directory=False))

    @unittest.skipUnless(os.name=="nt","Real Windows junction needs Windows")
    def test_windows_actual_junction_refused(self):
        dest=self.root/"junction"
        cp=subprocess.run(["cmd.exe","/d","/c","mklink","/J",str(dest),str(self.root/"sub")],
                          capture_output=True,text=True)
        self.assertEqual(cp.returncode,0,cp.stderr+cp.stdout)
        try:
            with self.assertRaises((ValueError,OSError)):self.load(["junction/ru.txt"])
        finally:os.rmdir(dest)


if __name__=="__main__":unittest.main()
