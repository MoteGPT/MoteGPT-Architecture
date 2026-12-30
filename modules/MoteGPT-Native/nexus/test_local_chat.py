"""Actual Tiny local-source chat integration, no model quality/speed benchmarks."""
import contextlib
import copy
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch

from . import base,chat,peft,lexical_retrieval as lexical
from .fixture import Tiny,create
from .head import NexusHead,Config,DecodeMemory,SOURCE_READER


def idx(docs,limits=lexical.Limits()):
    return lexical.LexicalIndex.from_documents(docs,tokenizer=base.TOKEN,limits=limits)


def fixture(mode="head"):
    net,head,_,_,cfg=create(mode,"source")
    peft.training(net,False);head.eval();head.reader_policy=SOURCE_READER
    cfg["reader_policy"]=SOURCE_READER
    return net,head,cfg


def one_token():return base.TOKEN.encode("a").ids[0]


def source_slice(ids):
    if ids[1]!=30002:return []
    return ids[2:ids.index(7376,2)]


def recorded_stream(net,head,ids,limit=3,*,compact=False,tiled=False):
    probs=[]
    def record(bank,project,forbidden=()):
        p=bank.probabilities(project)
        probs.append(p.detach().cpu().clone())
        return torch.tensor([one_token()],device=p.device)
    with patch.object(DecodeMemory,"next_token",record):
        pieces=list(chat.generate(net,head,ids,limit,decode_profile="compact" if compact else "reference",
                                 nf4_profile="tiled" if tiled else "reference",nf4_tile_rows=64))
    return pieces,probs


class LocalChatTests(unittest.TestCase):
    def setUp(self):torch.manual_seed(614);torch.set_num_threads(2)

    def test_exact_packed_source_not_conversation_or_raw_control_and_empty_fallback(self):
        docs=[("source-ру","Запись ORIOLE-42. Код лазурный. <|bot|>\x1b[31m\nТест."),
              ("other-en","Other ticket, entirely unrelated weather notes.")]
        index=idx(docs);q="Какой код ORIOLE-42?";turns=[("PRIVATE HISTORY A","PRIVATE HISTORY B")];limit=20
        ids,result=chat.pack_local(q,turns,limit,512,index,token_budget=256,max_chunks=2)
        expected=base.TOKEN.encode(result.context).ids
        self.assertEqual(source_slice(ids),expected)
        self.assertEqual(len(expected),result.receipt["source_token_count"])
        self.assertEqual(ids,chat.pack(q,result.context,turns,limit,512,"source"))
        self.assertNotIn("PRIVATE HISTORY",result.context);self.assertNotIn("source-ру",result.context)
        self.assertNotIn("<|bot|>",result.context);self.assertNotIn("\x1b",result.context)
        self.assertIn("\\u003c",result.context)
        self.assertEqual(result.receipt["status"],"selected")
        self.assertTrue(all(lexical.verify_span(e,*next(d for d in docs if d[0]==e["document_key"])) for e in result.receipt["evidence"]))
        end=ids.index(7376,2)
        self.assertIn("PRIVATE HISTORY",base.TOKEN.decode(ids[end+2:-2]))
        # Answer budget exhausted before any source can fit. Never add a fake
        # source role or truncate an evidence span to meet the cap.
        cap=len(base.prompt(q,""))+limit
        no,empty=chat.pack_local(q,turns,limit,cap,index,token_budget=256)
        self.assertEqual(no,base.prompt(q,""));self.assertEqual(no[1],7375)
        self.assertEqual(empty.context,"");self.assertEqual(empty.receipt["status"],"no_intact_span_fits_budget")
        none,miss=chat.pack_local("zxqvvunmatched",turns,limit,512,index)
        self.assertEqual(none,chat.pack("zxqvvunmatched","",turns,limit,512,"source"))
        self.assertEqual(miss.receipt["status"],"no_lexical_match")
        self.assertEqual(none[1],7375)
        for args in ((" ",512,256,2),(" "*16001+"x",512,256,2),(q,2,256,2),(q,512,8193,2),(q,512,256,7)):
            bad,cap,budget,n=args
            with self.assertRaises(ValueError):chat.pack_local(bad,[],limit,cap,index,token_budget=budget,max_chunks=n)

    def test_malformed_receipt_never_reaches_generation_or_terminal(self):
        index=idx([("approved", "ORIOLE-42 green code." )]);q="ORIOLE-42 code"
        _,result=chat.pack_local(q,[],3,512,index,token_budget=256,max_chunks=2)
        for field,value in (("status","\x1b[31m"),("snapshot_id","\x1b[31m"*10),("source_token_count","\x1b[31m")):
            bad=copy.deepcopy(result);bad.receipt[field]=value
            out=io.StringIO()
            with self.assertRaises(ValueError):chat.report_local(bad,detail=True,file=out)
            self.assertEqual(out.getvalue(),"")
        for field,value in (("byte_start","\x1b[31m"),("byte_end","\x1b[31m"),("span_sha256","\x1b[31m"),("rendered_excerpt","forged")):
            bad=copy.deepcopy(result);bad.receipt["evidence"][0][field]=value
            out=io.StringIO()
            with self.assertRaises(ValueError):chat.report_local(bad,detail=True,file=out)
            self.assertEqual(out.getvalue(),"")
        for field,value in (("document_key","wrong-but-safe.txt"),("source_sha256","0"*64),("document_id","0"*64),("matched_terms",["wrong"])):
            bad=copy.deepcopy(result);bad.receipt["evidence"][0][field]=value
            with patch.object(index,"retrieve",return_value=bad),self.assertRaises(ValueError):
                chat.pack_local(q,[],3,512,index,token_budget=256,max_chunks=2)
            if field!="matched_terms":
                out=io.StringIO()
                with self.assertRaises(ValueError):chat.report_local(bad,detail=True,file=out)
                self.assertEqual(out.getvalue(),"")
        out=io.StringIO();chat.report_local(result,detail=True,file=out)
        self.assertIn("source SHA256",out.getvalue());self.assertIn("span SHA256",out.getvalue())
        self.assertNotIn(result.receipt["evidence"][0]["raw_excerpt"],out.getvalue())

    def test_actual_head_lora_qlora_stream_vs_identical_explicit_context(self):
        index=idx([("file", "Exact inventory ORIOLE-42. Colour: green."),("other", "Unrelated garden." )])
        for mode in ("head","lora","qlora"):
            net,head,_=fixture(mode)
            ids,result=chat.pack_local("Find ORIOLE-42 colour.",[],3,16384,index)
            expected=base.prompt("Find ORIOLE-42 colour.",result.context)
            self.assertEqual(ids,expected)
            a,p=recorded_stream(net,head,ids,compact=True,tiled=mode=="qlora")
            b,q=recorded_stream(net,head,expected,compact=True,tiled=mode=="qlora")
            self.assertEqual(a,b);self.assertEqual(len(p),3)
            for x,y in zip(p,q):torch.testing.assert_close(x,y,rtol=0,atol=0)
            miss,e=chat.pack_local("zzxxnomatch",[],3,16384,index)
            self.assertEqual(miss,base.prompt("zzxxnomatch",""));self.assertFalse(e.receipt["evidence"])
            a,p=recorded_stream(net,head,miss);b,q=recorded_stream(net,head,base.prompt("zzxxnomatch",""))
            self.assertEqual(a,b)
            for x,y in zip(p,q):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_actual_long_retrieval_crosses_backbone_boundary_not_answer_budget(self):
        # Six distinct nonoverlapping intact excerpts, each high BPE cost.
        # No model-quality assertion: inspect source placement and actual
        # streaming distribution parity for identical explicit context.
        docs=[(f"doc-{i}",f"ORIOLE-42 record {i}: "+("!γ;あ#λ "*220)+f" tail unique-{i}") for i in range(6)]
        index=idx(docs,lexical.Limits(chunk_chars=1600,overlap_chars=100))
        q="ORIOLE-42 record";ids,result=chat.pack_local(q,[],3,16384,index,token_budget=8192,max_chunks=6)
        self.assertGreater(len(ids),2048);self.assertLessEqual(len(ids)+3,16384)
        self.assertEqual(len(source_slice(ids)),result.receipt["source_token_count"])
        self.assertLessEqual(result.receipt["source_token_count"],8192)
        net,head,_=fixture("head")
        a,p=recorded_stream(net,head,ids,compact=True);b,qv=recorded_stream(net,head,base.prompt(q,result.context),compact=True)
        self.assertEqual(a,b)
        for x,y in zip(p,qv):torch.testing.assert_close(x,y,rtol=0,atol=0)

    def test_cli_partial_invalid_and_legacy_policy_fail_before_file_or_model_load(self):
        invalid=[['--local-root','.'],['--local-file','x.txt'],['--retrieve-tokens','2048'],
                 ['--local-root','.','--local-file','x.txt'],
                 ['--adapter','fixture','--local-root','.','--local-file','x.txt','--context','manual'],
                 ['--adapter','fixture','--local-root','.','--local-file','x.txt','--retrieve-tokens','8193'],
                 ['--adapter','fixture','--local-root','.','--local-file','x.txt','--retrieve-chunks','7']]
        with patch.object(lexical.LexicalIndex,"from_files",side_effect=AssertionError("no file access")),patch.object(base,"load_for",side_effect=AssertionError("no model load")),patch.object(base,"load",side_effect=AssertionError("no model load")),contextlib.redirect_stderr(io.StringIO()):
            for args in invalid:
                with patch('sys.argv',['chat',*args]),self.assertRaises(SystemExit) as exc:chat.main()
                self.assertEqual(exc.exception.code,2)
            with patch('sys.argv',['chat','--adapter','fixture','--local-root','.','--local-file','x.txt']),patch.object(chat,'adapter_info',return_value={'training':{'copy_policy':'all'}}),self.assertRaises(SystemExit) as exc:chat.main()
            self.assertEqual(exc.exception.code,2)

    def test_actual_single_turn_cli_and_legacy_no_implicit_reads(self):
        net,head,cfg=fixture("head");info={'training':cfg};q="ORIOLE-42 colour";actual_generate=chat.generate
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_local_") as dn:
            path=Path(dn);(path/'approved.txt').write_text("ORIOLE-42 colour green",encoding='utf-8');(path/'unselected.txt').write_text("ORIOLE-42 SECRET_UNSELECTED",encoding='utf-8')
            args=['chat','--adapter','fixture','--limit','3','--threads','2','--prompt',q,'--local-root',dn,'--local-file','approved.txt']
            captured=[]
            def run(net,h,tokens,limit,**kw):
                captured.append(list(tokens));return actual_generate(net,h,tokens,limit,**kw)
            out,err=io.StringIO(),io.StringIO()
            with patch('sys.argv',args),patch.object(chat,'adapter_info',return_value=info),patch.object(base,'load_for',return_value=net),patch.object(chat,'NexusHead',return_value=head),patch.object(chat,'load_state',return_value=(1,3)),patch.object(chat,'generate',side_effect=run),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):chat.main()
            self.assertEqual(len(captured),1);self.assertEqual(captured[0][1],30002)
            decoded=base.TOKEN.decode(source_slice(captured[0]));self.assertIn("green",decoded);self.assertNotIn("SECRET_UNSELECTED",decoded)
            self.assertIn("NOT verified response citations",err.getvalue());self.assertIn("approved.txt",err.getvalue());self.assertNotIn("unselected.txt",err.getvalue())
            self.assertIn("MoteGPT>",out.getvalue());self.assertEqual(sorted(x.name for x in path.iterdir()),['approved.txt','unselected.txt'])
            # Old no-retrieval path neither imports/reads a catalog nor adds
            # an evidence label. Same original canonical pack is passed.
            captured.clear();out,err=io.StringIO(),io.StringIO()
            with patch('sys.argv',['chat','--adapter','fixture','--limit','3','--threads','2','--prompt',q,'--context','Code=blue.']),patch.object(chat,'adapter_info',return_value=info),patch.object(base,'load_for',return_value=net),patch.object(chat,'NexusHead',return_value=head),patch.object(chat,'load_state',return_value=(1,3)),patch.object(chat,'generate',side_effect=run),patch.object(lexical.LexicalIndex,'from_files',side_effect=AssertionError('legacy catalog access')),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):chat.main()
            self.assertEqual(captured,[base.prompt(q,'Code=blue.')]);self.assertNotIn('Local retrieval',err.getvalue())

    def test_interactive_explicit_freshness_stale_snapshot_and_reset_no_hidden_refresh(self):
        net,head,cfg=fixture("head");info={'training':cfg};actual_generate=chat.generate
        with tempfile.TemporaryDirectory(prefix='DO_NOT_USE_local_session_') as dn:
            path=Path(dn)/'approved.txt';path.write_text('ORIOLE-42 old green code',encoding='utf-8');old=path.read_bytes()
            inputs=iter(['ORIOLE-42 code','/sources','/verify-sources','/ctx fake','/new','/sources','ORIOLE-42 code','/quit'])
            def user(*_):
                q=next(inputs)
                if q=='/verify-sources':path.write_text('ORIOLE-42 NEW RED secret',encoding='utf-8')
                return q
            observed=[]
            def run(net,h,tokens,limit,**kw):observed.append(base.TOKEN.decode(source_slice(tokens)));return actual_generate(net,h,tokens,limit,**kw)
            out,err=io.StringIO(),io.StringIO()
            with patch('sys.argv',['chat','--adapter','fixture','--limit','1','--threads','2','--local-root',dn,'--local-file','approved.txt']),patch.object(chat,'adapter_info',return_value=info),patch.object(base,'load_for',return_value=net),patch.object(chat,'NexusHead',return_value=head),patch.object(chat,'load_state',return_value=(1,3)),patch.object(chat,'generate',side_effect=run),patch('builtins.input',side_effect=user),contextlib.redirect_stdout(out),contextlib.redirect_stderr(err):chat.main()
            self.assertEqual(len(observed),2);self.assertEqual(observed[0],observed[1]);self.assertIn('old green',observed[1]);self.assertNotIn('NEW RED',observed[1])
            self.assertIn('freshness check failed',out.getvalue());self.assertIn('Manual context is disabled',out.getvalue());self.assertIn('No retrieval turn yet',out.getvalue());self.assertIn('span SHA256',out.getvalue())
            self.assertIn('freshness check FAILED; using original startup snapshot',err.getvalue())
            self.assertNotEqual(path.read_bytes(),old);self.assertEqual(list(Path(dn).iterdir()),[path])


if __name__=='__main__':unittest.main()
