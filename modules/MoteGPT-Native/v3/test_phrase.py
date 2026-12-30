import unittest
import torch
from .phrase_memory import PhraseMemory,mix

class PhraseTests(unittest.TestCase):
    def test_isolation(self):
        m=PhraseMemory()
        for x in [9,8,7,6,9,8,7]:m.push(x)
        self.assertEqual(list(m.distribution()),[6])
        self.assertEqual(PhraseMemory().distribution(),{})
        m.push(30000)
        for x in [9,8,7]:m.push(x)
        self.assertFalse(m.distribution())

    def test_longest(self):
        m=PhraseMemory()
        for x in [9,8,7,6,5,4,8,7,6,2,9,8,7,6]:m.push(x)
        self.assertEqual(list(m.distribution()),[5])
        for _ in range(500):m.push(2)
        self.assertLessEqual(len(m.entries[2,2]),32)

    def test_normalization(self):
        scores=torch.randn(2,20)
        weights=[{}, {3:.25,8:.15}]
        out=mix(scores,weights)
        expected=scores.softmax(-1)
        expected[1]*=.6
        expected[1,3]+=.25
        expected[1,8]+=.15
        torch.testing.assert_close(out.exp(),expected)
