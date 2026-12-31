"""Manuscript invariants that do not need TeX or a timing device."""
from pathlib import Path
import re
import unittest

import build_paper as paper


class PaperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).parent
        cls.source = (cls.root / "MANUSCRIPT.md").read_text(encoding="utf-8")
        cls.proofs = [paper.proof_source(cls.root, name) for name in paper.PROOFS]
        cls.text = "\n".join([cls.source, *cls.proofs])
        cls.tex = "\n".join(paper.render(cls.source, cls.proofs))

    def test_structure(self):
        for label in ("Purpose", "Methods", "Results", "Conclusion"):
            self.assertIn(r"\textbf{" + label + ".}", self.tex)
        self.assertEqual(self.tex.count(r"\tablecaption{"), self.text.count("**Table "))
        self.assertEqual(self.tex.count(r"\label{proof:"), len(self.proofs))
        self.assertEqual(self.tex.count(r"\begin{equation}") + self.tex.count(r"\begin{equation*}"), self.text.count("$$") // 2)
        self.assertNotRegex(self.text, r"\b(?:TODO|FIXME|TBD|PLACEHOLDER)\b|\?\?")
        self.assertNotRegex(self.tex, r"(?m)^\s*(?:#{1,3} |\*\*Table |!\[Figure )")
        for theorem in ("Theorem 1.", "Theorem 2.", "Theorem 3.", "Proposition 4.",
                        "Proposition A.1.", "Proposition A.2.", "Theorem 8."):
            self.assertIn(theorem, self.text)

    def test_figures_and_local_targets(self):
        figures = list(paper.FIGURE.finditer(self.text))
        self.assertGreaterEqual(len(figures), 2)
        self.assertEqual(len(figures), self.tex.count(r"\includegraphics[width=\linewidth]"))
        for figure in figures:
            for ext in (".png", ".pdf"):
                self.assertTrue((self.root / (figure[3] + ext)).is_file())
        for target in re.findall(r"\]\(([^)]+)\)", self.text):
            if not target.startswith("https://"):
                self.assertTrue((self.root / target.split("#")[0]).is_file(), target)

    def test_references_follow_citation_order(self):
        urls = re.findall(r"\]\((https://[^)]+)\)", self.text)
        self.assertEqual(list(dict.fromkeys(urls)), list(paper.REFERENCES))
        citations = re.findall(r"\\cite\{(source\d+)\}", self.tex)
        entries = re.findall(r"\\bibitem\{(source\d+)\}", self.tex)
        self.assertEqual(list(dict.fromkeys(citations)), entries)
        self.assertEqual(len(entries), len(paper.REFERENCES))

    def test_nested_appendices(self):
        self.assertIn("](boundary/LOWER.md)", self.proofs[4])
        self.assertIn("](PANELS.md)", self.proofs[4])
        self.assertIn("](boundary/lower.py)", self.proofs[5])
        self.assertIn("](boundary/SIDE.md)", self.source)

    def test_missing_caption(self):
        with self.assertRaisesRegex(ValueError, "Missing table caption"):
            list(paper.render_blocks("| Row |\n|---|\n| 1 |"))

    def test_unsafe_equation(self):
        with self.assertRaises(ValueError):
            paper.equation(r"\input{file}")
