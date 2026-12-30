import unittest
import torch
from .experts import Experts
from .cli import Session
from .evidence import Document
from .ranker import order, load


class Tests(unittest.TestCase):
    def test_table(self):
        doc = "key;size;grade\nZ-81;800;Gold\nZ-82;16;Silver"
        self.assertEqual(self.app.lookup(doc, "grade Z-81?").answer, "Gold")
        self.assertFalse(self.app.lookup(doc, "grade 800?").answer)
        self.assertFalse(self.app.lookup(doc + "\nZ-81;4;Low", "grade Z-81?").answer)
        self.assertFalse(
            self.app.lookup(doc.replace("size", "grade"), "grade Z-81?").answer
        )

    def test_substitution(self):
        self.assertEqual(
            self.app.compute("nums=[13,-61,5]; print(min(nums))")[1], "-61"
        )
        for q in [
            "x=[1]; print(open(x))",
            "x=[1]; print(42)",
            "x=[1]; print(sum(x)); print(3)",
            'x=[1]; print("x")',
        ]:
            self.assertIsNone(self.app.compute(q))

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.app = Experts()

    def test_negative(self):
        for case in [
            "Item 45. Book 78. Color: Blue.",
            "Item 45. Color: Red. Color: Blue.",
            "Item 45. Color: 4.8.",
            "Item 45. Color: -3.",
            "Item 45. Color: 22/33.",
            "Item 45. Color: Light Blue.",
            "Item 45.\nColor: Blue.",
            "Item 455. Color: Red.",
            "Item 45. Color: Red.\nItem 45. Color: Blue.",
            "Item 45. Color: Red, Color: Blue.",
        ]:
            with self.subTest(case=case):
                self.assertFalse(self.app.lookup(case, "Color 45?").answer)

    def test_positive(self):
        s = "Book 802, color: Red.\nBook 81, color: Green. Book 83, color: Blue."
        hit = self.app.lookup(s, "What color for 81?")
        self.assertEqual((hit.answer, hit.line), ("Green", 2))
        self.assertIn(hit.quote, s)
        self.assertEqual(
            self.app.lookup("Заказ А-77. Партия: 00034.", "Партия А-77?").answer,
            "00034",
        )

    def test_compute(self):
        for q in [
            "print(open(1))",
            "print(1);print(3)",
            "a=print(0)",
            "print(2**50000)",
            "print(max([3,5])) + 1",
            "print(tuple(range(10)))",
            "print([0]*5000)",
            "print(max([1,3],key=str))",
            "print(2)\nprint(3)",
        ]:
            self.assertIsNone(self.app.compute(q), q)
        self.assertEqual(
            self.app.compute("Что выведет программа: print(sorted([-37,45,0,0])[-2])?")[
                1
            ],
            "0",
        )
        self.assertEqual(self.app.compute("print('abcdef'[::-1])")[1], "fedcba")

    def test_integration(self):
        s = Session(None)
        s.doc = Document("Item 113, batch: A-105.")
        self.assertIn("A-105", s.reply("/expert batch 113?"))
        s.reply("/file")
        self.assertIsNone(s.experts)
        self.assertIsNone(s.engine)
        self.assertIn("17", s.reply("/expert max([17,12])"))

    def test_order(self):
        m = load()
        self.assertEqual(order(m, [21, -50, 7, 7, 0]), [-50, 0, 7, 7, 21])
        self.assertIsNone(order(m, [True, 2]))
        self.assertIsNone(order(m, [10**13, 1]))
        self.assertIsNone(order(m, []))

    def test_layouts(self):
        z = self.app.lookup(
            "Parcel 800\nfloor: 12\nzone: Azur\n\nParcel 900\nzone: Rose", "zone 800?"
        )
        self.assertEqual((z.answer, z.line, z.quote), ("Azur", 3, "zone: Azur"))
        self.assertEqual(
            self.app.lookup("Sector: Indigo belongs to T-784.", "Sector T-784?").answer,
            "Indigo",
        )
        for doc in [
            "Box 42\nvalue: -4",
            "Box 42\nvalue: 4\nvalue: 5",
            "Box 42\n\nvalue: 4",
            "Box 42\nvalue: 4.9",
            "Box 42\nvalue: 4\nvalue: 4.9",
        ]:
            with self.subTest(doc=doc):
                self.assertFalse(self.app.lookup(doc, "value 42?").answer)
