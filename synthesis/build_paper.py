"""Typeset the research manuscript with Tectonic and the Springer Nature class.

Use --appendices for the proofs, --class-file for a local sn-jnl.cls
and --tex-output to keep an editable LaTeX source with inline references.
The build uses only cached TeX packages and a local copy of the class.
A figure is a paragraph of its own, ![Figure 1. Caption](figures/name.png).
The PDF of the same name next to it is typeset.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from urllib.parse import urljoin, urlsplit


ROOT = "https://github.com/htvarkali/SecondLook/blob/main/synthesis/"
PROOFS = ("PRICE.md", "PANELS.md", "SPENDING.md", "EVIDENCE.md",
          "boundary/UPPER.md", "boundary/LOWER.md", "boundary/LIMIT.md",
          "boundary/SIDE.md", "boundary/TRANSFER.md", "cache/QUALITY.md",
          "cache/TRANSFER.md", "cache/MINIMAX.md",
          "boundary/MONOTONE.md", "scale/MOVE.md", "scale/REPAIR.md",
          "scale/BATCH.md", "retrieval/FIXED.md", "retrieval/SHARP.md", "retrieval/ORACLE.md",
          "sequential/UNIVERSAL.md", "sequential/LENGTHS.md", "sequential/EXPIRY.md",
          "sequential/HIERARCHY.md", "sequential/MATROID.md",
          "stream/SHARED.md", "stream/LEVELS.md")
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
FIGURE = re.compile(r"!\[Figure (\d+)\. ([^\n]+)\]\((figures/[a-z0-9_]+)\.png\)")
COMMANDS = set("""
alpha beta gamma delta epsilon eta theta lambda mu nu pi rho sigma tau phi psi omega
Delta Gamma Lambda Sigma Phi Omega ell Pr mathbb mathbf mathrm mathcal text
textnormal operatorname frac tfrac dfrac sqrt binom sum prod int max min arg log
exp sup inf lim le leq ge geq ne neq approx equiv sim simeq in notin subset
subseteq substack setminus mid cap cup to mapsto implies iff cdot times pm mp Rightarrow
left right lfloor rfloor lceil rceil lvert rvert big Big bigl Bigl bigr Bigr
cdots ldots dots quad qquad longrightarrow infty hat bar overline underbrace overset
liminf limsup downarrow varepsilon rm varphi kappa ln ast square widehat tag partial supset varnothing displaystyle top star
""".split())
ESCAPE.update({"×": r"\ensuremath{\times}", "·": r"\ensuremath{\cdot}",
               "–": "--", "’": "'", "è": r"\`{e}", "ö": r'\"{o}'})
REFERENCES = json.loads(Path(__file__).with_name("references.json").read_text(encoding="utf-8"))
CITATIONS = {url: i for i, url in enumerate(REFERENCES, 1)}

PREAMBLE = r"""
\documentclass[pdflatex,sn-mathphys-num]{sn-jnl}
\usepackage{graphicx,amsmath,amssymb,booktabs,microtype,needspace,array}
\emergencystretch=1em
\raggedbottom
\newsavebox{\results}
\newlength{\intervalwidth}
\newcommand{\measureinterval}[1]{\sbox{\results}{#1}%
  \ifdim\wd\results>\intervalwidth\setlength{\intervalwidth}{\wd\results}\fi}
\newcommand{\estimate}[2]{#1\enspace\makebox[\intervalwidth][l]{#2}}
\makeatletter
\newcommand{\tablecaption}[1]{\begingroup\def\@captype{table}\caption{#1}\endgroup}
\makeatother
"""


def escape(text):
    return "".join(ESCAPE.get(ch, ch) for ch in text)


def equation(source):
    """Accept mathematical notation and reject file access and macro definitions."""
    checked = source
    for env in ("aligned", "cases"):
        checked = checked.replace(r"\begin{" + env + "}", "").replace(r"\end{" + env + "}", "")
    unknown = set(re.findall(r"\\([A-Za-z]+)", checked)) - COMMANDS
    if unknown or any(c in source.replace(r"\%", "") for c in ("^^", "#", "%", "$", "\0")):
        raise ValueError(f"Unsupported equation {source!r}, unknown commands {unknown}")
    return source


def display(source):
    math = equation(source.strip())
    if r"\tag{" in math:
        return r"\begin{equation*}" + math + r"\end{equation*}"
    return r"\begin{equation}" + math + r"\end{equation}"


def inline(text):
    out, start = [], 0
    for match in TOKEN.finditer(text):
        out.append(escape(text[start:match.start()]))
        start = match.end()
        if match["link"]:
            if match["link"] in PROOFS:
                key = chr(65 + PROOFS.index(match["link"]))
                url = urljoin(ROOT, match["link"])
                label = inline(match["label"])
                out.append(rf"\ifdefined\withproofs\hyperref[proof:{key}]{{{label}}}\else\href{{{url}}}{{{label}}}\fi")
                continue
            url = urljoin(ROOT, match["link"])
            if urlsplit(url).scheme != "https" or re.search(r"[{}\\^]", url):
                raise ValueError(f"Unsupported URL {url!r}")
            if url in CITATIONS:
                out.append(inline(match["label"]) + rf"~\cite{{source{CITATIONS[url]}}}")
                continue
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


def table(lines, caption):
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

    # Keep captions with their tables, in the same order as the Markdown.
    if header[0] in ("Comparison", "Policy"):
        width = 101 if header[0] == "Comparison" else 154
        cols = rf">{{\raggedright\arraybackslash}}p{{{width}pt}}" + cols[1:]
        if header[0] == "Comparison":
            header[1] = "Starts"
    heading = " & ".join(inline(v) for v in header)
    body = "\n".join(" & ".join(cell(v) for v in row) + r"\\" for row in data)
    return rf"""
\par\medskip\noindent
\begin{{minipage}}{{\linewidth}}
\centering\small\setlength{{\tabcolsep}}{{4pt}}%
{measure}%
\sbox{{\results}}{{\begin{{tabular}}{{@{{}}{cols}@{{}}}}
\toprule {heading}\\\midrule {body}\bottomrule
\end{{tabular}}}}%
\begin{{minipage}}{{\ifdim\wd\results>\linewidth\linewidth\else\wd\results\fi}}
\tablecaption{{{inline(caption)}}}
\ifdim\wd\results>\linewidth
\resizebox{{\linewidth}}{{!}}{{\usebox{{\results}}}}%
\else\usebox{{\results}}\fi
\end{{minipage}}\end{{minipage}}\par\medskip
"""


def render_blocks(body, *, appendix=None):
    parts = body.split("$$")
    if len(parts) % 2 == 0:
        raise ValueError("Unclosed display equation")
    table_number = figure_number = 0
    for i, part in enumerate(parts):
        if i % 2:
            yield display(part)
            continue
        if i and part.startswith("\n\n"):
            yield r"\par"
        blocks = re.split(r"\n\s*\n", part.strip())
        caption = None
        for index, block in enumerate(blocks):
            if not block:
                continue
            if caption and not block.startswith("|"):
                raise ValueError("Expected a table immediately after its caption")
            if block == "## Supplementary analyses":
                yield r"""\clearpage\section*{Supplementary analyses}
\setcounter{section}{0}
\renewcommand{\thesection}{S\arabic{section}}
\renewcommand{\theHsection}{supplement.\arabic{section}}"""
            elif block.startswith("**Table "):
                table_number += 1
                prefix = f"**Table {table_number}.** "
                if not block.startswith(prefix):
                    raise ValueError(f"Expected {prefix}")
                caption = block[len(prefix):]
            elif block.startswith("|"):
                if not caption:
                    raise ValueError("Missing table caption")
                yield table(block.splitlines(), caption)
                caption = None
            elif block.startswith("!["):
                match = FIGURE.fullmatch(" ".join(block.splitlines()))
                figure_number += 1
                if not match or int(match[1]) != figure_number:
                    raise ValueError(f"Expected Figure {figure_number}")
                name = match[3].split("/")[1]
                yield (r"\begin{figure}[tbp]\centering\includegraphics[width=\linewidth]{"
                       + name + r".pdf}\caption{" + inline(match[2]) + r"}\end{figure}")
            elif block.startswith("* "):
                yield r"\begin{itemize}\setlength{\itemsep}{2pt}"
                for item in block.splitlines():
                    if not item.startswith("* "):
                        raise ValueError("Expected a single line per list item")
                    yield r"\item " + inline(item[2:])
                yield r"\end{itemize}"
            elif block.startswith(("## ", "### ")):
                level, label = block.split(" ", 1)
                kind = "section" if level == "##" and not appendix else "subsection"
                label = re.sub(r"^S?[0-9]+\. ", "", label)
                reserve = 7 if kind == "section" else 5
                yield rf"\par\Needspace{{{reserve}\baselineskip}}\{kind}{{{inline(label)}}}"
            else:
                paragraph = inline(" ".join(block.splitlines()))
                yield paragraph
                if index + 1 < len(blocks):
                    yield r"\par"
        if caption:
            raise ValueError("Missing table after caption")


def front_matter(source):
    title, subtitle, heading, rest = re.split(r"\n\s*\n", source.strip(), maxsplit=3)
    if (not title.startswith("# ") or not re.fullmatch(r"\*[^*]+\*", subtitle)
            or heading != "## Abstract"):
        raise ValueError("Expected a title, italic subtitle and abstract")
    paragraphs = re.split(r"\n\s*\n", rest, maxsplit=5)
    if len(paragraphs) != 6 or not paragraphs[4].startswith("**Keywords:** "):
        raise ValueError("Expected a structured abstract and keywords")
    for part, label in zip(paragraphs, ("Purpose", "Methods", "Results", "Conclusion")):
        if not part.startswith(f"**{label}.** "):
            raise ValueError(f"Expected {label} in the abstract")
    abstract = "\n\n".join(inline(p) for p in paragraphs[:4])
    keywords = paragraphs[4].removeprefix("**Keywords:** ")
    return inline(title[2:]), inline(subtitle[1:-1]), abstract, inline(keywords), paragraphs[5]


def bibliography():
    yield r"\par\Needspace{10\baselineskip}\begin{thebibliography}{99}"
    for number, (url, entry) in enumerate(REFERENCES.items(), 1):
        if urlsplit(url).scheme != "https" or re.search(r"[{}\\^\s]", url):
            raise ValueError(f"Unsupported reference URL {url!r}")
        short = re.search(r"arXiv:[0-9.]+", entry)
        if short:
            link = r"\href{" + url.replace("#", r"\#") + "}{" + short[0] + "}"
            citation = escape(entry).replace(short[0], link)
        else:
            citation = escape(entry) + r" \url{" + url + "}"
        yield rf"\bibitem{{source{number}}} {citation}"
    yield r"\end{thebibliography}"


def proof_source(root, name):
    """Resolve links relative to the appendix file for the combined document."""
    content = (root / name).read_text(encoding="utf-8")
    def link(match):
        target = match[1]
        if urlsplit(target).scheme:
            return match[0]
        url = urljoin(ROOT + name, target)
        return "](" + (url[len(ROOT):] if url.startswith(ROOT) else target) + ")"
    return re.sub(r"\]\(([^)]+)\)", link, content)


def render(source, proofs=()):
    title, subtitle, abstract, keywords, body = front_matter(source)
    yield PREAMBLE
    if proofs:
        yield r"\def\withproofs{1}"
    yield rf"""\hypersetup{{pdftitle={{{title}}},pdfsubject={{{subtitle}}},pdfkeywords={{{keywords}}}}}
\begin{{document}}
\title{{{title}}}
\author{{Research draft}}
\affil{{{subtitle}}}
\abstract{{{abstract}}}
\keywords{{{keywords}}}
\pdfbookmark[1]{{Abstract}}{{abstract}}
\maketitle
\clearpage"""
    yield from render_blocks(body)
    if proofs:
        chapters = []
        for index, proof in enumerate(proofs):
            heading, content = proof.strip().split("\n", 1)
            if not heading.startswith("# "):
                raise ValueError(f"Expected a title in {PROOFS[index]}")
            chapters.append((chr(ord("A") + index), inline(heading[2:]), content.strip()))
        yield r"""\par\Needspace{10\baselineskip}
\section*{Technical appendices}\label{proofs}\medskip"""
        for key, heading, _ in chapters:
            yield rf"""\noindent\hyperref[proof:{key}]{{\textbf{{{key}}}\quad {heading}}}%
\dotfill\pageref{{proof:{key}}}\par\smallskip"""
        yield r"\begin{appendices}"
        for key, heading, content in chapters:
            # Prevent an isolated last word on a long appendix heading.
            heading = "~".join(heading.rsplit(" ", 1))
            yield rf"""\par\Needspace{{12\baselineskip}}
\setcounter{{equation}}{{0}}
\setcounter{{table}}{{0}}
\renewcommand{{\theHtable}}{{appendix{key}.\arabic{{table}}}}
\section{{{heading}}}\label{{proof:{key}}}"""
            yield from render_blocks(content, appendix=key)
        yield r"\end{appendices}"
    yield from bibliography()
    yield r"\end{document}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--appendices", action="store_true", help="Include the technical appendices")
    parser.add_argument("--class-file", type=Path, default=os.getenv("SN_JNL_CLASS"),
                        help="Local sn-jnl.cls (default: SN_JNL_CLASS or beside the source)")
    parser.add_argument("--tex-output", type=Path, help="Save the generated .tex source")
    parser.add_argument("source", type=Path, nargs="?", default=Path("MANUSCRIPT.md"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("MANUSCRIPT.pdf"))
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("Expected a PDF output path")
    if args.tex_output and args.tex_output.suffix.lower() != ".tex":
        parser.error("Expected a .tex source output path")
    cls = args.class_file or args.source.with_name("sn-jnl.cls")
    if not cls.is_file():
        parser.error("Supply Springer Nature's sn-jnl.cls with --class-file or SN_JNL_CLASS")
    proofs = []
    if args.appendices:
        proofs = [proof_source(args.source.parent, name) for name in PROOFS]
    tex = "\n".join(render(args.source.read_text(encoding="utf-8"), proofs))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        shutil.copyfile(cls, root / "sn-jnl.cls")
        (root / "paper.tex").write_text(tex, encoding="utf-8")
        for name in sorted(set(re.findall(r"\\includegraphics\[width=\\linewidth\]\{([a-z0-9_]+\.pdf)\}", tex))):
            shutil.copyfile(args.source.with_name("figures") / name, root / name)
        subprocess.run(["tectonic", "-C", "--untrusted", "--keep-logs", "paper.tex"],
                       cwd=root, check=True, timeout=90,
                       env={**os.environ, "SOURCE_DATE_EPOCH": "0"})
        log = (root / "paper.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"Missing character:|Overfull \\[hv]box|undefined (citations|references)", log):
            raise ValueError("Missing glyphs, unresolved links or overflow. Check Tectonic warnings.")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes((root / "paper.pdf").read_bytes())
        if args.tex_output:
            args.tex_output.parent.mkdir(parents=True, exist_ok=True)
            args.tex_output.write_text(tex + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
