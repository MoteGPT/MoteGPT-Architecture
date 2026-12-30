import json,tempfile,unittest
from pathlib import Path
import numpy as np
from evolve_r2 import *
class Tests(unittest.TestCase):
    def test_oracle(self):
        for op in range(4):
            for a in range(16):
                for b in range(16):
                    r=(op,a,b); label=oracle(r)
                    self.assertTrue(verify(r,label))
                    self.assertFalse(verify(r,(label+1)%16))
        for r in [(True,0,1),(4,0,0),(0,16,1),(1,1.0,2)]:
            with self.assertRaises(ValueError):oracle(r)
    def test_split(self):
        s=splits();all_rows=sum(s.values(),[])
        self.assertEqual(len(set(all_rows)),len(all_rows))
        for op,a,b in all_rows:
            if op in (0,2):self.assertLessEqual(a,b)
    def test_select(self):
        pool=splits()['pool'];m=Model(1)
        scores=rank(m,pool,np.random.default_rng(1),set())
        for arm in ARMS:
            chosen,_=select(pool,scores,arm,np.random.default_rng(2),set())
            next_rows,_=select(pool,scores,arm,np.random.default_rng(3),set(chosen))
            self.assertEqual(len(chosen),96);self.assertEqual(len(set(chosen)|set(next_rows)),192)
            for op in (1,2,3):self.assertEqual(sum(r[0]==op for r in chosen),32)
    def test_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            m=Model(1);m.update(splits()['replay']);p=Path(d)/'m.npz';m.save(p)
            self.assertEqual(m.digest(),Model.load(p).digest())
    def test_gate(self):
        b={'old':{'correct':10,'nll':1},'new':{'correct':1,'nll':2}}
        self.assertFalse(gate(b,b))
        self.assertTrue(gate(b,{'old':{'correct':9,'nll':1.09},'new':{'correct':3,'nll':1.96}}))
        self.assertFalse(gate(b,{'old':{'correct':8,'nll':1.01},'new':{'correct':4,'nll':1.9}}))
    def test_replay(self):
        a=json.loads(Path('evidence/receipt.json').read_text())
        b=json.loads(Path('replay_check/receipt.json').read_text())
        def stable(o):
            if isinstance(o,list):return [stable(v) for v in o]
            if isinstance(o,dict):return {k:stable(v) for k,v in o.items() if not k.endswith('seconds')}
            return o
        self.assertEqual(stable(a),stable(b));self.assertFalse(a['frontier_go'])
    def test_export(self):
        rows=[json.loads(line) for line in Path('evidence/sample-frontier.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows),96);parts=splits()
        for row in rows:
            self.assertIn(tuple(row['task']),parts['pool']);self.assertTrue(verify(row['task'],row['oracle_label']))
            self.assertEqual(row['messages'][1]['content'],str(row['oracle_label']))
        self.assertEqual(len(set(row['task_id'] for row in rows)),96)
    def test_fixed_budget(self):
        a=json.loads(Path('evidence/receipt.json').read_text())
        for s in SEEDS:
            z=[x for x in a['results'] if x['seed']==s]
            self.assertEqual(z[0]['source_digest'],z[1]['source_digest'])
            for c,d in zip(z[0]['cycles'],z[1]['cycles']):
                for key in ('steps','rollouts','training_examples','replay_sha'):self.assertEqual(c[key],d[key])
    def test_nonfinite_update_rollback(self):
        m=Model(1);m.w[-1][0]=1e308
        arrays=[a.copy() for a in m.w+m.m+m.v];step=m.step
        with self.assertRaises(FloatingPointError):m.update([(0,1,1)])
        self.assertEqual(step,m.step)
        for a,b in zip(arrays,m.w+m.m+m.v):np.testing.assert_array_equal(a,b)
        with self.assertRaises(ValueError):m.update([])
        with self.assertRaises(ValueError):m.update([(0,1,1)],float('inf'))
    def test_paired_identity(self):
        from copy import deepcopy
        m=Model(1);a=assess(m,splits()['test']);b=deepcopy(a)
        b['old']['records'].reverse()
        with self.assertRaises(ValueError):paired(a,b)
    def test_capacity_import_isolated(self):
        import evolve_r2
        before=evolve_r2.vectors
        import capacity_control
        self.assertIs(evolve_r2.vectors,before)
        self.assertTrue(callable(capacity_control.fit))
if __name__=='__main__':unittest.main(verbosity=2)
