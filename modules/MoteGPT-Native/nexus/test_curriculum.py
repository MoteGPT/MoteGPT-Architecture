"""Generator, transactional sampler, exact checkpoint/warm-start invariants.
Synthetic fixtures only, no held-out corpus or quality/throughput measurements.
"""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import torch
from . import curriculum as c,base,train,peft
from .engine import optimize_step
from .fixture import create,Tiny
from .head import NexusHead,Config
from .chunks import PROFILE as SEGMENT_PROFILE
from .train import HOME,save_state,load_state,read_checkpoint,warm_start


def real_fixture():
    rows=[]
    for i in range(12):
        question=f"Natural QA fixture {i}"
        prefix=base.prompt(question," fixture"*300 if i>=8 else "")
        rows.append((prefix+[4+i]*(1+i*3)+[7376,30001],len(prefix)))
    return rows


def rehash(row):
    row["record_id"]=c.digest({k:v for k,v in row.items() if k!="record_id"})
    return row


class RecordTests(unittest.TestCase):
    def setUp(self):torch.set_num_threads(2)

    def test_worlds_pairing_alignment_and_namespaces(self):
        for width in (256,384,1024,3072,8192):
            rows=[c.make_record(614,i,width) for i in range(20)]
            records=[r for r,_ in rows]
            self.assertEqual(set(r["task"] for r in records),set(c.TASKS))
            self.assertEqual(set(r["lang"] for r in records),set(c.LANGS))
            self.assertEqual(len(set(r["record_id"] for r in records)),20)
            for i,j in ((0,1),(6,7),(4,9),(10,11),(16,17),(14,19)):
                self.assertEqual(records[i]["scenario_id"],records[j]["scenario_id"])
                self.assertEqual(records[i]["family"],records[j]["family"])
                self.assertEqual(records[i]["lang"],records[j]["lang"])
            for i,j in ((0,1),(6,7),(10,11),(16,17)):
                self.assertNotIn(records[i]["answer"],c.context_text(records[j]))
                self.assertEqual(records[j]["source_spans"],[])
                self.assertEqual(records[j]["status"],"absent")
            for r,(ids,start) in rows:
                self.assertEqual(c.validate(r,expected_split="train"),r)
                self.assertEqual(ids[:start],base.prompt(r["question"],c.context_text(r)))
                self.assertEqual(ids[start:-2],base.TOKEN.encode(r["answer"]).ids)
                self.assertEqual(ids[-2:],[7376,30001])
                self.assertLessEqual(len(ids)-1,width)
                self.assertNotIn(r["record_id"],c.context_text(r))
            if width==3072:self.assertTrue(any(start>2048 for _,(_,start) in rows))
        qa,qaids=c.make_record(614,0,384,"qa_only")
        tr,trids=c.make_record(614,0,384,"train")
        self.assertNotEqual(qa["scenario_id"],tr["scenario_id"])
        self.assertNotEqual(qa["record_id"],tr["record_id"])
        self.assertNotEqual(qa["family"],tr["family"])
        with self.assertRaises(ValueError):c.prepare(qa,384)
        self.assertEqual(c.prepare(qa,384,qa=True),qaids)
        self.assertEqual(c.make_record(614,0,384), (tr,trids))

    def test_exact_counterfactual_pair_opaque_ids_and_citation_tokens(self):
        extract_ranks=set();extract_positions=set();winner_ranks=set();winner_positions=set();ref_suffixes=set()
        pairs=0;citations=0
        def independently_token_span(encoding,start,end):
            out=[(i,a,b) for i,(a,b) in zip(encoding.ids,encoding.offsets) if a<end and b>start]
            self.assertTrue(out)
            self.assertEqual(out[0][1],start);self.assertEqual(out[-1][2],end)
            self.assertTrue(all(start<=a<b<=end for _,a,b in out))
            return [i for i,_,_ in out]
        for seed in (614,2718,20261224):
            for width in (256,384,1536,3072):
                for i,j in ((0,1),(6,7),(10,11),(16,17)):
                    present,_=c.make_record(seed,i,width)
                    absent,_=c.make_record(seed,j,width)
                    evidence={x["doc_id"] for x in present["source_spans"]}
                    self.assertEqual(len(evidence),1);eid=next(iter(evidence))
                    self.assertEqual(present["question"],absent["question"])
                    self.assertEqual(present["scenario_id"],absent["scenario_id"])
                    self.assertEqual([d for d in present["docs"] if d["doc_id"]!=eid],absent["docs"])
                    self.assertEqual(len(present["docs"]),len(absent["docs"])+1)
                    self.assertNotIn(present["answer"],c.context_text(absent))
                    ids=[d["doc_id"] for d in present["docs"]]
                    self.assertTrue(all(len(x.rsplit("-",1)[1])==6 for x in ids))
                    extract_ranks.add(sorted(ids).index(eid)==0)
                    extract_positions.add(ids.index(eid)==0);pairs+=1
                for i,j in ((4,9),(14,19)):
                    resolved,_=c.make_record(seed,i,width)
                    conflict,_=c.make_record(seed,j,width)
                    self.assertEqual(resolved["scenario_id"],conflict["scenario_id"])
                    self.assertEqual([d["doc_id"] for d in resolved["docs"]],[d["doc_id"] for d in conflict["docs"]])
                    a=c.parse_docs(resolved["docs"],resolved["lang"],resolved["family"])
                    b=c.parse_docs(conflict["docs"],conflict["lang"],conflict["family"])
                    changed=[i for i,(x,y) in enumerate(zip(a,b)) if x[2].group()!=y[2].group()]
                    self.assertEqual(len(changed),1)
                    chosen=a[changed[0]]
                    self.assertEqual(int(chosen[2]["version"]),int(b[changed[0]][2]["version"])+1)
                    self.assertEqual(chosen[2]["value"],resolved["answer"])
                    evidence_ids={x["doc_id"] for x in conflict["source_spans"]}
                    ordered=[x[0] for x in a if x[0] in evidence_ids]
                    self.assertEqual(len(ordered),2)
                    winner_ranks.add(sorted(ordered).index(chosen[0]))
                    winner_positions.add(ordered.index(chosen[0]))
                    ctx=c.context_text(conflict);answer=conflict["answer"]
                    se=base.TOKEN.encode(ctx);te=base.TOKEN.encode(answer)
                    for docid,kind,m in b:
                        if docid not in evidence_ids:continue
                        v=m["value"];ds=ctx.index("["+docid+"] "+m.group())
                        ta=answer.index("["+docid+"]="+v)
                        self.assertEqual(independently_token_span(se,ds+1,ds+1+len(docid)),
                                         independently_token_span(te,ta+1,ta+1+len(docid)))
                        self.assertEqual(independently_token_span(se,ds+len(docid)+3+m.start("value"),ds+len(docid)+3+m.end("value")),
                                         independently_token_span(te,ta+len(docid)+3,ta+len(docid)+3+len(v)))
                        citations+=1
                    pairs+=1
                compose,_=c.make_record(seed,2,width)
                source=c.parse_docs(compose["docs"],compose["lang"],compose["family"])
                link=next(r for r in source if r[1]=="link")
                ref=link[2]["ref"];ref_suffixes.add(ref.rsplit("-",1)[1])
                self.assertEqual(len(ref.rsplit("-",1)[1]),6)
                self.assertEqual(len([r for r in source if r[1]=="code" and r[2]["entity"]==ref]),1)
        self.assertEqual(pairs,72)
        self.assertEqual(citations,48)
        self.assertEqual(extract_ranks,{False,True})
        self.assertEqual(extract_positions,{False,True})
        self.assertEqual(winner_ranks,{0,1})
        self.assertEqual(winner_positions,{0,1})
        self.assertGreater(len(ref_suffixes),1)

    def test_independent_parser_rejects_rehashed_bad_gold(self):
        r,_=c.make_record(614,0,384)
        bad=copy.deepcopy(r);bad["answer"]="not-the-answer"
        with self.assertRaisesRegex(ValueError,"gold"):c.validate(rehash(bad))
        bad=copy.deepcopy(r);bad["source_spans"][0]["char_end"]+=1
        with self.assertRaisesRegex(ValueError,"gold"):c.validate(rehash(bad))
        bad=copy.deepcopy(r);bad["docs"].append(bad["docs"][0])
        with self.assertRaises(ValueError):c.validate(rehash(bad))
        # An actually missing target becomes present if we insert the genuine
        # counterfactual evidence. A forged absent label must not remain valid.
        absent,_=c.make_record(614,1,384)
        evidence=next(d for d in r["docs"] if r["answer"] in d["text"])
        bad=copy.deepcopy(absent);bad["docs"].append(evidence)
        with self.assertRaisesRegex(ValueError,"gold"):c.validate(rehash(bad))
        qa,_=c.make_record(614,0,384,"qa_only")
        qa["split"]="train";qa["family"]="ticket";qa["scenario_id"]=qa["scenario_id"].replace("qa_only","train")
        with self.assertRaises(ValueError):c.prepare(rehash(qa),384)

    def test_catalog_manifest_fixture(self):
        with tempfile.TemporaryDirectory(prefix="catalog_qa_",dir=HOME) as dn:
            with patch.object(c,"HOME",Path(dn).resolve()):
                meta=c.write_catalog("case",10,384,614,"qa_only")
                path=Path(dn).resolve()/"curriculum_data"/"qa_only"/"case"
                self.assertEqual(meta["usage"],"DO_NOT_TRAIN")
                self.assertEqual(meta["data_sha"],c.file_sha(path/"records.jsonl"))
                self.assertEqual(json.loads((path/"manifest.json").read_text()),meta)
                for line in (path/"records.jsonl").read_text().splitlines():
                    self.assertEqual(c.validate(json.loads(line),expected_split="qa_only")["split"],"qa_only")
                with self.assertRaises(FileExistsError):c.write_catalog("case",1,384,614,"qa_only")


class SamplerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(614);torch.set_num_threads(2)
        self.source=real_fixture()

    def sampler(self,width=256,share=60,seed=614):
        return c.Sampler(self.source,"DO_NOT_USE_fixture",width,seed,share,fixture=True)

    def test_transaction_replay_and_one_pass(self):
        s=self.sampler();initial=s.snapshot()
        plan=s.plan(3,1)
        self.assertEqual(s.snapshot(),initial)
        other=s.plan(3,1)
        self.assertEqual(plan,other)
        with self.assertRaises(ValueError):s.commit(plan,plan.targets+1)
        self.assertEqual(s.snapshot(),initial)
        s.commit(plan,plan.targets)
        with self.assertRaises(ValueError):s.commit(other,other.targets)
        restored=self.sampler();restored.restore(s.snapshot(),1,plan.targets)
        self.assertEqual(s.plan(3,2),restored.plan(3,2))
        while True:
            p=s.plan(3,s.state["run_steps"]+1)
            if p is None:break
            s.commit(p,p.targets)
        state=s.snapshot()
        self.assertEqual(set(state["used_real"]),set(s.eligible))
        self.assertEqual(len(state["used_real"]),len(set(state["used_real"])))
        self.assertGreater(state["synthetic_targets"],0)
        self.assertGreaterEqual(100*state["real_targets"],45*(state["real_targets"]+state["synthetic_targets"]))
        bad=copy.deepcopy(state);bad["used_real"].append(bad["used_real"][0])
        with self.assertRaises(ValueError):restored.restore(bad,state["run_steps"],state["run_targets"])
        with self.assertRaises(ValueError):c.Sampler(self.source,"unapproved",256,614)

    def test_pair_width_cursor_survives_warm_stage_and_medium_choices(self):
        source=[]
        for i in range(24):
            prefix=base.prompt(f"Natural QA fixture {i}")
            source.append((prefix+[4+i%20]*60+[7376,30001],len(prefix)))
        def sampler(width):
            return c.Sampler(source,"DO_NOT_USE_pair_fixture",width,614,fixture=True)
        s=sampler(1024)
        calls={}
        original=c.make_record
        def record(seed,index,width,split):
            calls[index]=width
            return original(seed,index,width,split)
        with patch.object(c,"make_record",side_effect=record),patch.object(s,"pick_width",return_value=768):
            while s.state["next_synth"]<1:
                plan=s.plan(1,s.state["run_steps"]+1);self.assertIsNotNone(plan);s.commit(plan,plan.targets)
        self.assertEqual(s.state["pair_widths"],{"0":768})
        before=s.snapshot()
        with self.assertRaisesRegex(ValueError,"pending counterfactual"):
            sampler(512).inherit(s.manifest,before,before["run_steps"],before["run_targets"])
        stage=sampler(1536);stage.inherit(s.manifest,before,before["run_steps"],before["run_targets"])
        width_calls=iter([512,384,1024,256,768,384,512,256,384,512,256,384])
        with patch.object(c,"make_record",side_effect=record),patch.object(stage,"pick_width",side_effect=lambda state:next(width_calls)):
            while stage.state["next_synth"]<10:
                plan=stage.plan(1,stage.state["run_steps"]+1);self.assertIsNotNone(plan);stage.commit(plan,plan.targets)
        self.assertEqual(calls[0],768)
        for i,j in ((0,1),(6,7),(4,9)):self.assertEqual(calls[i],calls[j])
        self.assertEqual(stage.state["pair_widths"],{})
        for cap in (1024,1200,1535):
            medium=sampler(cap);choices=[]
            for i in range(32):
                temp=medium.snapshot();temp["next_synth"]=i
                choices.append(medium.pick_width(temp))
            self.assertTrue(any(x>=768 for x in choices));self.assertLessEqual(max(choices),cap)
            self.assertFalse(medium.manifest["long_quota_active"])
        self.assertTrue(sampler(1536).manifest["long_quota_active"])

    def test_impossible_cursor_and_tampered_plan_rejected(self):
        s=self.sampler();p=s.plan(1,1);s.commit(p,p.targets)
        before=s.snapshot()
        fake=copy.deepcopy(before);fake["next_synth"]=100
        fake["task_counts"],fake["lang_counts"]=c.expected_counts(100)
        with self.assertRaisesRegex(ValueError,"impossible"):
            self.sampler().restore(fake,before["run_steps"],before["run_targets"])
        fake["task_counts"]={k:0 for k in c.TASKS};fake["task_counts"]["extract"]=100
        with self.assertRaisesRegex(ValueError,"exact deterministic"):
            self.sampler().restore(fake,before["run_steps"],before["run_targets"])
        plan=s.plan(2,2)
        tampered=copy.deepcopy(plan);tampered.state["run_targets"]+=1
        with self.assertRaisesRegex(ValueError,"transaction"):
            s.commit(tampered,tampered.targets)
        tampered=copy.deepcopy(plan);tampered.rows[0][0][0]=17
        with self.assertRaisesRegex(ValueError,"transaction"):
            s.commit(tampered,tampered.targets)
        self.assertEqual(s.snapshot(),before)
        old_manifest=copy.deepcopy(s.manifest);old_manifest["recipe"]="grounded-budget-v1"
        old_manifest["sha256"]=c.digest({k:v for k,v in old_manifest.items() if k!="sha256"})
        with self.assertRaisesRegex(ValueError,"recipe"):
            self.sampler().inherit(old_manifest,before,before["run_steps"],before["run_targets"])

    def test_warm_lineage_reset_new_context(self):
        first=self.sampler()
        p=first.plan(3,1);first.commit(p,p.targets)
        before=first.snapshot()
        next_stage=self.sampler(384,50)
        next_stage.inherit(first.manifest,before,1,p.targets)
        self.assertEqual(next_stage.state["used_real"],before["used_real"])
        self.assertEqual(next_stage.state["next_synth"],before["next_synth"])
        self.assertEqual(next_stage.state["run_steps"],0)
        self.assertEqual(next_stage.state["run_targets"],0)
        p2=next_stage.plan(4,1);next_stage.commit(p2,p2.targets)
        tail=next_stage.state["used_real"][len(before["used_real"]):]
        self.assertFalse(set(tail)&set(before["used_real"]))
        wrong=self.sampler(384,60,615)
        with self.assertRaises(ValueError):wrong.inherit(first.manifest,before,1,p.targets)

    def test_checkpoint_exact_resume_and_head_to_lora_warm_start(self):
        state=create("head","source")
        net,head,opt,execution,cfg=state
        s=self.sampler();cfg.update(curriculum=s.manifest,segments=SEGMENT_PROFILE)
        first=s.plan(3,1)
        _,count=optimize_step(net,head,opt,first.rows,"cpu",execution);s.commit(first,count)
        with tempfile.TemporaryDirectory(prefix="curri_ck_qa_",dir=HOME) as dn:
            path=Path(dn).resolve()
            save_state(path,head,opt,cfg,1,count,base_model=net,sampler=s)
            resumed=create("head","source")
            rnet,rhead,ropt,rexc,rcfg=resumed
            rs=self.sampler();rcfg.update(curriculum=rs.manifest,segments=SEGMENT_PROFILE)
            with self.assertRaises(ValueError):load_state(path,rhead,base_model=rnet)
            self.assertEqual(load_state(path,rhead,optimizer=ropt,configuration=rcfg,base_model=rnet,sampler=rs,allow_fixture=True),(1,count))
            p1=s.plan(3,2);p2=rs.plan(3,2);self.assertEqual(p1,p2)
            _,a=optimize_step(net,head,opt,p1.rows,"cpu",execution);s.commit(p1,a)
            _,b=optimize_step(rnet,rhead,ropt,p2.rows,"cpu",rexc);rs.commit(p2,b)
            self.assertEqual(s.snapshot(),rs.snapshot())
            for x,y in zip(head.parameters(),rhead.parameters()):
                torch.testing.assert_close(x,y,rtol=0,atol=0)
            info,ck=read_checkpoint(path,allow_fixture=True)
            nxt=create("lora","source");nnet,nhead,nopt,_,_=nxt
            ns=self.sampler(384,50)
            receipt=warm_start(info,ck,nhead,nnet,ns,"fixture")
            self.assertEqual(receipt["sampler"],"inherited")
            self.assertEqual(ns.state["used_real"],ck["sampler"]["used_real"])
            self.assertEqual(len(nopt.state),0)
            for k,v in nhead.state_dict().items():torch.testing.assert_close(v,ck["adapter"][k],rtol=0,atol=0)
            self.assertTrue(all(m.B.abs().sum().item()==0 for m in nnet.modules() if isinstance(m,peft.LoRALinear)))

    def test_missing_pinned_train_does_not_load_model_or_create_run(self):
        with tempfile.TemporaryDirectory(prefix="no_train_fixture_",dir=HOME) as dn:
            path=Path(dn).resolve()/"run"
            args=["nexus.train","--run","fixture","--curriculum","grounded-v2","--context","256","--threads","2"]
            with patch("sys.argv",args),patch.object(train,"directory",return_value=path),patch.object(train,"prepared",side_effect=FileNotFoundError("Pinned train is absent")),patch.object(base,"load_for") as load:
                with self.assertRaises(FileNotFoundError):train.main()
                load.assert_not_called()
            self.assertFalse(path.exists())

    def test_train_entry_point_on_isolated_fixture(self):
        # Exercise main, including real train-only branch, actual optimizer,
        # curriculum manifest and checkpoint save; substitute only weights/data
        # that are unavailable on cloud and a private QA run destination.
        with tempfile.TemporaryDirectory(prefix="DO_NOT_USE_cli_",dir=HOME) as dn:
            path=Path(dn).resolve()/"qa_run"
            source=[{"ids":ids,"resp_start":start} for ids,start in self.source]
            def prepared(root,split):
                self.assertEqual(split,"train")
                return source,base.TRAIN_SHA
            original_sampler=c.Sampler
            def fixture_sampler(*args,**kw):
                return original_sampler(*args,**kw,fixture=True)
            def make_head(**kw):
                return NexusHead(Config(width=24,heads=2,head_dim=8,vocab=30003,context=16384),**kw)
            args=["nexus.train","--run","fixture","--device","cpu","--curriculum","grounded-v2",
                  "--copy-policy","source","--context","256","--batch","3","--max-steps","1",
                  "--microbatch","1","--threads","2","--backbone-mode","grouped","--hidden-cache-mib","0"]
            with patch("sys.argv",args),patch.object(train,"directory",return_value=path),patch.object(train,"prepared",side_effect=prepared),patch.object(c,"Sampler",side_effect=fixture_sampler),patch.object(train,"NexusHead",side_effect=make_head),patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()):
                train.main()
            info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck["step"],1)
            first_state=copy.deepcopy(ck["sampler"])
            # Resume the same exact CLI fixture. Real production default still
            # rejects it; only private test adapters get the explicit override.
            args[args.index("--max-steps")+1]="2";args.append("--resume")
            with patch("sys.argv",args),patch.object(train,"directory",return_value=path),patch.object(train,"prepared",side_effect=prepared),patch.object(c,"Sampler",side_effect=fixture_sampler),patch.object(train,"NexusHead",side_effect=make_head),patch.object(base,"load_for",side_effect=lambda *a,**kw:Tiny().requires_grad_(False).eval()),patch.object(train,"adapter_info",side_effect=lambda p:read_checkpoint(p,allow_fixture=True)[0]),patch.object(train,"read_checkpoint",side_effect=lambda p,*a,**kw:read_checkpoint(p,allow_fixture=True)):
                train.main()
            info,ck=read_checkpoint(path,allow_fixture=True)
            self.assertEqual(ck["step"],2)
            self.assertEqual(ck["sampler"]["used_real"][:len(first_state["used_real"])],first_state["used_real"])
            self.assertEqual(info["sampler"]["run_targets"],ck["targets"])
            self.assertEqual(json.loads((path/"curriculum.json").read_text()),ck["training"]["curriculum"])
            self.assertTrue(ck["training"]["curriculum"]["fixture"])
            with self.assertRaises(ValueError):train.adapter_info(path)

if __name__=="__main__":unittest.main(verbosity=2)
