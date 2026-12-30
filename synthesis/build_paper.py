"""Typeset MANUSCRIPT.md with Python 3.10+ and Tectonic using its local cache.

Run python3 build_paper.py [--appendices] [MANUSCRIPT.md] [MANUSCRIPT.pdf].
With --appendices, include the four proof files beside MANUSCRIPT.md.
Supported syntax includes headings, links, emphasis, tables and dollar math.
Rendering is offline. Tectonic needs a populated cache with STIX Two fonts.
"""
import argparse
import os
from pathlib import Path
import re
import subprocess
import tempfile
from urllib.parse import urljoin, urlsplit

ROOT = "https://github.com/htvarkali/curvature-research/blob/main/synthesis/"
PROOFS = ("SPENDING.md", "LINEAR.md", "GROWING.md", "THEORY.md")
ESCAPE = {c: "\\" + c for c in "#%&_{}$"}
ESCAPE.update({"~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
               "\\": r"\textbackslash{}", "−": r"\ensuremath{-}"})
TOKEN = re.compile(
    r"\$(?P<math>[^$\n]+)\$|"
    r"\[(?P<label>[^\]\n]+)\]\((?P<link>[^\s()]+)\)|"
    r"\*\*(?P<bold>[^*]+)\*\*|\*(?P<italic>[^*]+)\*|"
    r"\x60(?P<code>[^\x60]+)\x60"
)
INTERVAL = re.compile(r"([-−]?\d+\.\d+) (\[[-−\d., ]+\])")
COMMANDS = set("""
alpha beta gamma delta epsilon eta theta lambda mu nu pi rho sigma tau phi psi omega
Delta Gamma Lambda Sigma Phi Omega ell Pr mathbb mathbf mathrm mathcal text
textnormal operatorname frac tfrac dfrac sqrt binom sum prod int max min arg log
exp sup inf lim le leq ge geq ne neq approx equiv sim simeq in notin subset
subseteq mid cap cup to mapsto implies iff cdot times pm mp Rightarrow
left right lfloor rfloor lceil rceil lvert rvert big Big bigl Bigl bigr Bigr
cdots ldots dots quad qquad infty hat bar overline underbrace overset
liminf limsup downarrow varepsilon tag rm
""".split())

PREAMBLE = r"""
\documentclass[11pt,letterpaper]{article}
\usepackage[hmargin=1.10in,top=0.97in,bottom=0.96in,headheight=15pt,headsep=15pt]{geometry}
\usepackage{amsmath,booktabs,graphicx,fancyhdr,xcolor,array,needspace}
\usepackage{unicode-math}
\setmainfont{STIXTwoText-Regular.otf}[BoldFont=STIXTwoText-Bold.otf,ItalicFont=STIXTwoText-Italic.otf]
\setmathfont{STIXTwoMath-Regular.otf}
\usepackage{microtype}
\definecolor{ink}{HTML}{142C43}
\definecolor{accent}{HTML}{006478}
\definecolor{muted}{HTML}{486079}
\usepackage[colorlinks,urlcolor=accent,linkcolor=accent,bookmarksopen]{hyperref}
\setcounter{secnumdepth}{-1}
\setlength{\parindent}{1.2em}
\setlength{\emergencystretch}{2em}
\setlength{\parskip}{2pt}
\linespread{1.03}
\renewcommand{\arraystretch}{1.16}
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000
\brokenpenalty=10000
\raggedbottom
\frenchspacing
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{muted}\runningtitle}
\fancyhead[R]{\small\sffamily\color{muted}Research draft}
\fancyfoot[C]{\small\color{muted}\thepage}
\renewcommand{\headrulewidth}{0.3pt}
\makeatletter
\renewcommand{\section}{\@startsection{section}{1}{0pt}{-12pt plus -3pt minus -2pt}
    {5pt}{\color{ink}\fontsize{15}{18}\selectfont\bfseries}}
\renewcommand{\subsection}{\@startsection{subsection}{2}{0pt}{-9pt plus -2pt minus -1pt}
    {3pt}{\color{ink}\fontsize{12}{14}\selectfont\bfseries}}
\makeatother
\newsavebox{\results}
\newlength{\intervalwidth}
\newcommand{\measureinterval}[1]{\sbox{\results}{#1}%
  \ifdim\wd\results>\intervalwidth\setlength{\intervalwidth}{\wd\results}\fi}
\newcommand{\estimate}[2]{#1\enspace\makebox[\intervalwidth][l]{#2}}
\newcommand{\paperTitle}[2]{
  \thispagestyle{plain}
  \noindent{\color{accent}\rule{\linewidth}{1.1pt}}\par
  \vspace{6pt}
  \noindent{\color{ink}\fontsize{18.5}{22}\selectfont\bfseries\raggedright #1\par}
  \vspace{2pt}
  \noindent{\color{muted}\large\itshape #2\par}
  \vspace{11pt}
}
"""


def escape(text):
    return "".join(ESCAPE.get(ch, ch) for ch in text)


def equation(source):
    """Accept mathematical notation and reject file access and macro definitions."""
    checked = source.removeprefix(r"\begin{aligned}").removesuffix(r"\end{aligned}")
    unknown = set(re.findall(r"\\([A-Za-z]+)", checked)) - COMMANDS
    if unknown or any(c in source.replace(r"\%", "") for c in ("^^", "#", "%", "$", "\0")):
        raise ValueError(f"Unsupported equation {source!r}, unknown commands {unknown}")
    return source


def display(source):
    math = equation(source.strip())
    # Break long strings of equalities at a clause boundary, keeping full-size type.
    if math.startswith(r"G=\max_i g_i\pi_i,\qquad") and "\nH/G" in math:
        math = math.replace("\\qquad\nH/G", "\\\\\nH/G")
        math = r"\begin{gathered}" + math + r"\end{gathered}"
    if math.startswith(r"h=\frac{L-\sqrt L}{d-1}"):
        math = math.replace("\n\\quad v_i", "\\\\\nv_i")
        math = r"\begin{gathered}" + math + r"\end{gathered}"
    return r"\[" + math + r"\]"


def inline(text):
    out, start = [], 0
    for match in TOKEN.finditer(text):
        out.append(escape(text[start:match.start()]))
        start = match.end()
        if match["link"]:
            url = urljoin(ROOT, match["link"])
            if urlsplit(url).scheme != "https" or re.search(r"[{}\\^]", url):
                raise ValueError(f"Unsupported URL {url!r}")
            target = re.sub(r"([%#&])", r"\\\1", url)
            out.append(r"\href{" + target + "}{" + inline(match["label"]) + "}")
        elif match["math"]:
            out.append("$" + equation(match["math"]) + "$")
        elif match["code"]:
            out.append(r"\texttt{" + escape(match["code"]) + "}")
        elif match["bold"]:
            out.append(r"\textbf{" + inline(match["bold"]) + "}")
        else:
            out.append(r"\emph{" + inline(match["italic"]) + "}")
    out.append(escape(text[start:]))
    return "".join(out)


def cell(value):
    # Align estimates separately from their bootstrap intervals.
    match = INTERVAL.fullmatch(value)
    if match:
        return r"\estimate{" + escape(match[1]) + "}{" + escape(match[2]) + "}"
    return inline(value)


def table(lines):
    if not all(line.startswith("|") and line.endswith("|") for line in lines):
        raise ValueError("Each table row must start and end with a vertical bar")
    rows = [[v.strip() for v in line[1:-1].split("|")] for line in lines]
    header, markers, *data = rows
    if any(len(row) != len(header) for row in rows) or any(
            not re.fullmatch(r":?-{3,}:?", m) for m in markers):
        raise ValueError(f"Invalid table near {header}")
    cols = "".join("c" if m.startswith(":") and m.endswith(":") else
                   "r" if m.endswith(":") else "l" for m in markers)
    intervals = (match[2] for row in data for v in row if (match := INTERVAL.fullmatch(v)))
    measure = "".join(r"\measureinterval{" + escape(v) + "}" for v in intervals)
    heading = " & ".join(r"\textbf{" + inline(v) + "}" for v in header)
    body = "\n".join(" & ".join(cell(v) for v in row) + r"\\" for row in data)
    # Keep the table with the preceding line and fit unusually wide data to the page.
    return rf"""
\par\nobreak\medskip
\begingroup\small\setlength{{\tabcolsep}}{{4pt}}%
{measure}%
\newcommand{{\rows}}{{\toprule {heading}\\\midrule {body}\bottomrule}}%
\sbox{{\results}}{{\begin{{tabular}}{{@{{}}{cols}@{{}}}}\rows\end{{tabular}}}}%
\noindent\ifdim\wd\results>\linewidth
\resizebox{{\linewidth}}{{!}}{{\usebox{{\results}}}}%
\else
\begin{{tabular*}}{{\linewidth}}{{@{{\extracolsep{{\fill}}}}{cols}@{{}}}}\rows\end{{tabular*}}%
\fi\par\endgroup\medskip
"""


def render_blocks(body, *, appendix=False):
    # Keep an equation with its introduction, even with blank lines in the source.
    parts = body.split("$$")
    if len(parts) % 2 == 0:
        raise ValueError("Unclosed display equation")
    for i, part in enumerate(parts):
        if i % 2:
            yield display(part)
            continue
        if i and part.startswith("\n\n"):
            yield r"\par"
        blocks = re.split(r"\n\s*\n", part.strip())
        for index, block in enumerate(blocks):
            if not block:
                continue
            if block.startswith("|"):
                yield table(block.splitlines())
            elif block.startswith("* "):
                yield r"\begin{itemize}\setlength{\itemsep}{2pt}"
                for item in block.splitlines():
                    if not item.startswith("* "):
                        raise ValueError("Expected a single line per list item")
                    yield r"\item " + inline(item[2:])
                yield r"\end{itemize}"
            elif block == "## Abstract":
                yield r"\pdfbookmark[1]{Abstract}{abstract}\noindent{\color{accent}\bfseries Abstract}\par\nobreak\noindent"
            elif block.startswith(("## ", "### ")):
                level, label = block.split(" ", 1)
                kind = "section" if level == "##" and not appendix else "subsection"
                reserve = 8 if kind == "section" else 5
                if label == "Reproducibility":
                    reserve = 22
                yield rf"\par\Needspace{{{reserve}\baselineskip}}\{kind}{{{inline(label)}}}"
                if label == "Reproducibility":
                    yield r"\small"
            else:
                yield inline(" ".join(block.splitlines()))
                if index + 1 < len(blocks):
                    yield r"\par"


def render(source, proofs=()):
    title, subtitle, body = re.split(r"\n\s*\n", source.strip(), maxsplit=2)
    if not title.startswith("# ") or not re.fullmatch(r"\*[^*]+\*", subtitle):
        raise ValueError("Expected title and italic subtitle")
    running_title = inline(title[2:].removeprefix("Statistical Limits and Computational Costs of "))
    title = inline(title[2:])
    yield PREAMBLE
    yield rf"""\newcommand{{\runningtitle}}{{{running_title}}}
\hypersetup{{pdftitle={{{title}}},pdfsubject={{{escape(subtitle[1:-1])}}}}}
\begin{{document}}
\paperTitle{{{title}}}{{{inline(subtitle[1:-1])}}}"""
    yield from render_blocks(body)
    if proofs:
        chapters = []
        for index, proof in enumerate(proofs):
            heading, content = proof.strip().split("\n", 1)
            if not heading.startswith("# "):
                raise ValueError(f"Expected a title in {PROOFS[index]}")
            chapters.append((chr(ord("A") + index), inline(heading[2:]), content.strip()))
        yield r"""\par\normalsize\Needspace{10\baselineskip}
\section{Technical appendices}\label{proofs}\medskip"""
        for key, heading, _ in chapters:
            yield rf"""\noindent\hyperref[proof:{key}]{{\textbf{{{key}}}\quad {heading}}}%
\dotfill\pageref{{proof:{key}}}\par\smallskip"""
        for key, heading, content in chapters:
            yield r"\Needspace{28\baselineskip}" if key == "A" else r"\clearpage"
            yield rf"""\fancyhead[R]{{\small\sffamily\hyperref[proofs]{{Appendix {key}}}}}
\section{{{key}. {heading}}}\label{{proof:{key}}}"""
            yield from render_blocks(content, appendix=True)
    yield r"\end{document}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appendices", action="store_true", help="Include proofs A through D")
    parser.add_argument("source", type=Path, nargs="?", default=Path("MANUSCRIPT.md"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("MANUSCRIPT.pdf"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("Expected a PDF output path")
    proofs = []
    if args.appendices:
        proofs = [args.source.with_name(name).read_text(encoding="utf-8") for name in PROOFS]
    tex = "\n".join(render(args.source.read_text(encoding="utf-8"), proofs))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        (root / "paper.tex").write_text(tex, encoding="utf-8")
        # Omit the build time so a second invocation can reproduce the same bytes.
        subprocess.run(["tectonic", "-C", "--untrusted", "--keep-logs", "paper.tex"],
                       cwd=root, check=True, timeout=90,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "0"})
        log = (root / "paper.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"Missing character:|Overfull \\[hv]box", log):
            raise ValueError("Missing glyphs or page overflow. Check Tectonic warnings.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes((root / "paper.pdf").read_bytes())


if __name__ == "__main__":
    main()
