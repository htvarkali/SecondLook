"""Check the manuscript structure without requiring a local TeX installation."""
from pathlib import Path
import re
import unittest

import build_paper as paper


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).parent
        cls.source = (root / "MANUSCRIPT.md").read_text(encoding="utf-8")
        cls.proofs = [(root / name).read_text(encoding="utf-8") for name in paper.PROOFS]
        cls.tex = "\n".join(paper.render(cls.source, cls.proofs))

    def test_structure(self):
        for label in ("Purpose", "Methods", "Results", "Conclusion"):
            self.assertIn(r"\textbf{" + label + ".}", self.tex)
        self.assertEqual(self.tex.count(r"\tablecaption{"), 6)
        self.assertEqual(self.tex.count(r"\label{proof:"), len(self.proofs))
        displays = sum(s.count("$$") // 2 for s in [self.source, *self.proofs])
        self.assertEqual(self.tex.count(r"\begin{equation}"), displays)
        self.assertEqual(self.tex.count(r"\label{eq:fractions}"), 1)
        self.assertEqual(self.tex.count(r"\eqref{eq:fractions}"), 4)

    def test_references_follow_citation_order(self):
        urls = re.findall(r"\]\((https://[^)]+)\)", self.source)
        self.assertEqual(list(dict.fromkeys(urls)), list(paper.REFERENCES))
        citations = re.findall(r"\\cite\{(source\d+)\}", self.tex)
        entries = re.findall(r"\\bibitem\{(source\d+)\}", self.tex)
        self.assertEqual(list(dict.fromkeys(citations)), entries)
        self.assertEqual(len(entries), len(paper.REFERENCES))

    def test_missing_caption(self):
        with self.assertRaisesRegex(ValueError, "Missing table caption"):
            list(paper.render_blocks("| Row |\n|---|\n| 1 |"))
