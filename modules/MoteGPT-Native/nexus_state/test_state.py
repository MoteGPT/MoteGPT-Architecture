"""Contract tests. No weight loading, optimization, or evaluation scores."""
import dataclasses as dc
import itertools
import re
import unittest
from unittest.mock import patch
from . import scenarios as s, rows, language as l

E,W=s.Event,s.World


class StateVM(unittest.TestCase):
    def test_integer_transfers_conserve_each_prefix(self):
        for a,b,n,who in itertools.product(range(2,7),range(2,7),(1,2),(0,1)):
            w=W((a,b),(E("send",who,n),E("half",1-who)),who)
            states=s.trace(w)
            self.assertTrue(all(sum(k)==a+b for k in states))
            for lang in s.LOCALES:
                names=s.NAMES["train"][lang][:2]
                for style in (0,1):
                    q=l.render(w,lang,names,style)
                    ans,observed=l.replay_text(*q,lang,"train")
                    self.assertEqual(observed,states)
                    self.assertEqual(ans,str(states[-1][who]))

    def test_order_and_independence_oracles(self):
        # Manually derived: 21 North, 8 South; add 5 North, send half North -> South=21.
        a=W((21,8),(E("new",0,5),E("half",0)),1)
        b=dc.replace(a,events=a.events[::-1])
        self.assertEqual(s.trace(a),((21,8),(26,8),(13,21)))
        self.assertEqual(s.trace(b)[-1],(16,18))
        # Two independent corrections commute. Both affect final answer after redistribution.
        c=W((31,22),(E("audit-",0,4),E("new",1,3),E("half",0)),1)
        d=dc.replace(c,events=(c.events[1],c.events[0],c.events[2]))
        self.assertEqual(s.trace(c)[-1],(14,38))
        self.assertEqual(s.trace(c)[-1],s.trace(d)[-1])
        self.assertFalse(s.admissible(c)) # no changing adjacent swap, although all operations matter
        self.assertTrue(s.admissible(d))  # now the correction touches the later half transfer
        for lang in s.LOCALES:
            self.assertEqual(l.replay_text(*l.render(c,lang,s.NAMES["train"][lang][:2],1),lang,"train")[0],"38")

    def test_order_free_and_invalid_swaps_are_not_witnesses(self):
        same=W((31,22),(E("half",0),E("half",0)),1)
        self.assertEqual(s.trace(same)[-1][1],45)
        for i in range(2):
            self.assertNotEqual(s.trace(dc.replace(same,events=(same.events[i],)))[-1][1],45)
        self.assertEqual(s.changing_swaps(same),())
        self.assertFalse(s.admissible(same))
        invalid=W((20,4),(E("half",0),E("close",1,8)),1)
        self.assertEqual(s.trace(invalid)[-1][1],6)
        with self.assertRaises(ValueError):s.trace(s.adjacent_swap(invalid,0))
        self.assertEqual(s.changing_swaps(invalid),())

    def test_both_worlds_need_the_same_witness_not_just_any_witness(self):
        a=W((33,32),(E("half",0),E("send",0,3),E("half",0),E("half",0)),1)
        b=dc.replace(a,opening=(30,32))
        self.assertTrue(s.admissible(a));self.assertTrue(s.admissible(b))
        self.assertEqual(s.changing_swaps(a),(1,));self.assertEqual(s.changing_swaps(b),(0,))
        self.assertEqual(s.shared_swaps((a,b)),())
        c=dc.replace(a,opening=(35,32))
        self.assertEqual(s.shared_swaps((a,c)),(1,))

    def test_bad_programs_fail_closed(self):
        for evs in ((E("close",1,9),E("half",0)),(E("send",0,25),E("half",1)),(E("half",1,1),),
                    (E("bad",0,1),),(E("new",False,1),),(E("new",0,True),),(E("send",0,-1),),
                    (E("new",0,0),),(E("new",0,512),),(E("new",0,1.0),),tuple([E("new",0,1)]*7)):
            with self.subTest(evs=evs),self.assertRaises(ValueError):
                s.trace(W((20,4),evs,1))
        for w in (W((3,1),(E("half",1),),0),W((True,12),(E("new",0,2),),0),W((2,0),(E("half",0),),-1)):
            with self.assertRaises(ValueError):s.trace(w)
        # Exact answer repeats an opening, later action is irrelevant to the asked team, or
        # deleting one necessary dependency makes an operation invalid: none admitted.
        self.assertFalse(s.admissible(W((20,10),(E("half",0),E("new",0,5)),1)))
        self.assertFalse(s.admissible(W((16,8),(E("half",0),E("close",1,8)),1)))
        self.assertFalse(s.admissible(W((6,7),(E("new",0,8),E("send",0,12),E("half",1)),0)))

    def test_parser_rejects_malformed_and_negative_traces(self):
        w=W((20,15),(E("close",0,6),E("half",0)),1)
        c,q=l.render(w,"en",("North","West"),0)
        for cx,qx in ((c.replace(": 6.",": 99."),q), (c.replace(": 6.",": 06."),q),
                      (c.replace("team West, rounding","team North, rounding"),q),
                      (c.replace("half its","all its"),q), (c,q.replace("West","South")),
                      (c,q+" 91"),(c.replace("tickets:", "tickets!"),q+"?"),
                      (c.replace("had 20","had 999"),q),(c+"\n",q)):
            with self.subTest(cx=cx,qx=qx),self.assertRaises(ValueError):
                l.replay_text(cx,qx,"en","train")
        with self.assertRaises(ValueError):l.replay_text(c,q,"en","qa_only")
        # Same length/valid vocabulary but changed role -> incorrect answer caught by delta oracle.
        changed=c.replace("team North: 6.","team West: 6.")
        self.assertNotEqual(l.replay_text(c,q,"en","train")[0],l.replay_text(changed,q,"en","train")[0])

    def test_split_is_shape_only_independent_of_phrasings_quantities_and_ask(self):
        a=W((12,8),(E("new",0,3),E("close",1,7),E("half",0)),0)
        b=W((900,100),(E("audit+",1,17),E("audit-",0,12),E("half",1)),1)
        self.assertEqual(s.family(a),s.family(b))
        self.assertEqual(s.partition(a),s.partition(b))
        for order in itertools.permutations(b.events):
            c=dc.replace(b,events=order)
            self.assertEqual(s.family(a),s.family(c));self.assertEqual(s.partition(a),s.partition(c))
        self.assertEqual([len(s.qa_shapes(i)) for i in range(2,7)],[1,3,11,31,76])


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ss={k:[rows.generate(913701,i,split=k) for i in range(10)] for k in ("train","qa_only")}

    def test_pair_roles_counts_materiality_and_prompt_no_gold(self):
        for split,ps in self.ss.items():
            for pair in ps:
                a,b=pair.worlds
                self.assertEqual(len(a.events),len(b.events))
                self.assertEqual([(e.kind,e.src) for e in a.events],[(e.kind,e.src) for e in b.events])
                self.assertEqual(sum(u!=v for u,v in zip(s.facts(a),s.facts(b))),1)
                self.assertTrue(pair.chronology_witnesses)
                for lang in s.LOCALES:
                    left,right=pair.items(lang)
                    c1,q1,g1=rows.text(left,expected_split=split);c2,q2,g2=rows.text(right,expected_split=split)
                    self.assertNotEqual(g1,g2); self.assertEqual(q1,q2)
                    self.assertEqual(len(c1),len(c2))
                    self.assertEqual(re.sub(r"[0-9]+","#",c1),re.sub(r"[0-9]+","#",c2))
                    self.assertEqual(sum(u!=v for u,v in zip(re.findall(r"\d+",c1),re.findall(r"\d+",c2))),1)
                    for w,c,q,g in ((a,c1,q1,g1),(b,c2,q2,g2)):
                        self.assertNotIn(g,c+q)
                        self.assertNotIn("ticket-group:",c+q);self.assertNotIn(s.RECIPE,c+q)
                        self.assertEqual(l.replay_text(c,q,lang,split)[0],g)
                        item=left if w==a else right
                        labels=tuple(s.NAMES[split][lang][k] for k in pair.actors)
                        for i in pair.chronology_witnesses:
                            alt=s.adjacent_swap(w,i)
                            probe, alt_q=l.render(alt,lang,labels,pair.style)
                            got,path=l.replay_text(probe,alt_q,lang,split)
                            self.assertEqual(alt_q,q);self.assertEqual(path,s.trace(alt));self.assertNotEqual(got,g)
                        for i in range(len(w.events)):
                            shorter=dc.replace(w,events=w.events[:i]+w.events[i+1:])
                            self.assertNotEqual(str(s.trace(shorter)[-1][w.ask]),g)
    def test_prepared_canonical_paired_mask_and_target_not_copied(self):
        from nexus import base
        from data_contract import validate_example
        for split,ps in self.ss.items():
            for p in ps:
                for lang in s.LOCALES:
                    sizes=[]
                    for item in p.items(lang):
                        c,q,a=rows.text(item,expected_split=split)
                        ids,i=rows.prepare(item,qa=split=="qa_only")
                        self.assertEqual(validate_example(ids,i),(ids,i))
                        self.assertEqual(ids[:i],base.prompt(q,c));self.assertEqual(ids[i:],base.TOKEN.encode(a).ids+[7376,30001])
                        self.assertEqual(base.TOKEN.decode(ids[i:-2]),a)
                        t=ids[i:-2];self.assertFalse(any(ids[k:k+len(t)]==t for k in range(i-len(t)+1)))
                        sizes.append((len(ids),i))
                    self.assertEqual(*sizes)

    def test_split_barriers_catalog_stability_and_tamper(self):
        a=self.ss["train"];b=self.ss["qa_only"]
        self.assertFalse({p.group_id for p in a}&{p.group_id for p in b})
        self.assertFalse({p.pair_id for p in a}&{p.pair_id for p in b})
        self.assertEqual(rows.generate(913701,6),a[6])
        itemids={v.item_id for p in a+b for lang in s.LOCALES for v in p.items(lang)}
        self.assertEqual(len(itemids),len(a+b)*4)
        ids, start=rows.prepare(a[3].items("ru")[0]); d=rows.row_digest(ids,start)
        self.assertNotEqual(d,rows.row_digest(ids,start+1));self.assertNotEqual(d,rows.row_digest(ids[:-1],start))
        item=b[0].items("ru")[0]
        with self.assertRaises(ValueError):rows.prepare(item)
        with self.assertRaises(ValueError):rows.prepare(dc.replace(item,split="train"))
        with self.assertRaises(ValueError):rows.prepare(item,qa=1)
        with self.assertRaises(ValueError):rows.prepare(dc.replace(a[0].items("en")[0],style=True))
        with self.assertRaises(ValueError):rows.prepare(item,30,qa=True)
        for v in (True,-1,2**70):
            with self.assertRaises(ValueError):rows.generate(v,0)
        for width in (0,32,255,2049,True):
            with self.assertRaises(ValueError):rows.generate(2,0,width=width)
        with patch.object(rows,"candidate",return_value=None) as tries:
            with self.assertRaisesRegex(ValueError,"bounded search"):rows.generate(84,0,max_tries=3)
            self.assertEqual(tries.call_count,3)

    def test_pinned_small_recipe_fingerprint(self):
        pair=rows.generate(913701,3,width=256)
        item=pair.items("en")[0]
        self.assertEqual(pair.group_id,"ticket-group:aa0ff603d998ae4f5497585c0aa7be1483d83c0254b6483362be505b37714fb8")
        self.assertEqual(pair.pair_id,"ticket-pair:72129823653a897abe26b32b2dd3e7bd65f1a31254fee15b16032240d774fffd")
        self.assertEqual(item.item_id,"ticket-item:775b1c0985b5e32b139b5610cb5d0bd0ea1ccb45a1d54bb6235f90fbcf3bffbc")
        self.assertEqual(rows.row_digest(*rows.prepare(item,256)),"28632869a67e8b425d1e366c68df029b9a3764964244725c0040f38349a2de91")

    def test_fail_closed_if_renderer_uses_wrong_role(self):
        item=self.ss["train"][0].items("en")[0]
        real=rows.render
        def wrong(w,lang,names,style):
            c,q=real(w,lang,names,style)
            return c,real(dc.replace(w,ask=1-w.ask),lang,names,style)[1]
        # Ensure final balances for chosen item differ before introducing mutation.
        self.assertNotEqual(*s.trace(item.world)[-1])
        with patch.object(rows,"render",side_effect=wrong),self.assertRaisesRegex(ValueError,"semantics"):
            rows.text(item)
        with self.assertRaises(rows.CopyableAnswer):rows._encode("42","How many?","42",512)

    def test_renderer_swap_oracle_cannot_be_bypassed(self):
        pair=self.ss["train"][0]; item=pair.items("en")[0]
        real=rows.render
        def wrong(w,lang,names,style):
            # Leave original exactly correct, but silently render it again for any order probe.
            return real(item.world,lang,names,style)
        with patch.object(rows,"render",side_effect=wrong),self.assertRaisesRegex(ValueError,"Reordered textual/program semantics"):
            rows.text(item)

    def test_production_engine_shifted_positions_no_optimizer(self):
        import torch
        from nexus import engine
        from types import SimpleNamespace
        batch=[rows.prepare(p.items(lang)[0]) for p,lang in zip(self.ss["train"][:2],s.LOCALES)]
        target_count=sum(len(ids)-start for ids,start in batch)
        observed=[]
        def fake_hidden(_base, rs, device, _ex, stop):
            n=max(len(r[0])-1 for r in rs);ids=torch.zeros(len(rs),n,dtype=torch.long)
            for i,(r,_) in enumerate(rs):ids[i,:len(r)-1]=torch.tensor(r[:-1])
            return torch.zeros(len(rs),n,4),ids
        def observe(_h,hidden,tokens,positions,labels,_p,ct,_ex,_device,**kwargs):
            observed.append((tokens.tolist(),positions.tolist(),labels.tolist(),ct))
            return hidden.new_zeros(())
        # Production group/shift logic; no actual model forward, grads, optimizer or training.
        with patch.object(engine,"hidden_groups",side_effect=fake_hidden),patch.object(engine,"accumulate_row",side_effect=observe):
            engine.accumulate_step(None,SimpleNamespace(match=torch.zeros(())),batch,"cpu",engine.Execution(),target_count)
        self.assertEqual(len(observed),len(batch))
        for (ids,i),(tok,positions,labels,ct) in zip(batch,observed):
            self.assertEqual(tok,ids[:-1]); self.assertEqual(positions,list(range(i-1,len(ids)-1)))
            self.assertEqual(labels,ids[i:]); self.assertEqual(ct,target_count)
            self.assertEqual(labels[:-2],ids[i:-2]);self.assertEqual(labels[-2:],[7376,30001])

if __name__=="__main__":unittest.main()
