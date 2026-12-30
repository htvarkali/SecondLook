# Reproducing the paper

[Read the manuscript](MANUSCRIPT.md) · [Download the PDF](MANUSCRIPT.pdf) · [Study plan](../PLAN.md) · [Next experiment](NEXT.md)

The article combines five closed timing experiments and a new three-start development study. Its strongest claims concern restrictions on **expected savings**. The data come from one machine. A free-look optimum and measured training time answer different questions.

| Question | Proof or protocol | Evidence |
|---|---|---|
| Can randomized lengths or a missed hit overcome the one-look limit? | [Sharp factors and ratio after misses](THEORY.md) · [Prior art](PRIOR.md) | [Measured prices and archived paths](BOUNDS.md) |
| Can adaptive jumps help if intermediate reads are free? | [Dominance, dual and sharpness](SPENDING.md) · [Precedents](SPENDING_PRIOR.md) | [Conditional upper bounds](MULTIPLE.md) |
| Is the opportunity large at 55% on a wider network? | [Frozen development design](../transferlab/PROTOCOL.md) | [Negative result](../transferlab/results/REPORT.md) · [Costs](../transferlab/results/NOTES.md) |
| Could changing the target create apparent room to save time? | [Post hoc grid comparison](OPPORTUNITY.md) | [Raw checkpoints](../transferlab/results/attempts.jsonl) |

### Offline verification

Use the repository root, Python 3.12 with NumPy, SciPy and PyTorch. The replay requires no data download or training. The order of these directories matters because earlier studies have different modules called frontier.

```sh
export PYTHONPATH=synthesis:transferlab:plaincheck:replicate:readcost:syncstudy:late:trial:crossings
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s synthesis
python -B -m unittest discover -s transferlab
python -B synthesis/estimate.py | diff - synthesis/BOUNDS.md
python -B synthesis/spending.py | diff - synthesis/MULTIPLE.md
python -B synthesis/opportunity.py transferlab/results | diff - synthesis/OPPORTUNITY.md
python -B transferlab/analyze.py transferlab/results | diff - transferlab/results/REPORT.md
```

The one-look tests compare 90 small panels against unrestricted randomized count rules, with and without a conditional cap. The sequential tests compare 120 cases against a separate linear program over binary histories. The scheduling tests enumerate all nonempty subsets on the two development grids. The original trial files and the analytical core in frontier.py stay frozen at [the design commit](https://github.com/htvarkali/curvature-research/commit/4dfede901ec7f98e6a920d76a6335ac34a54a96f). The low-level ceiling routine assumes valid nonnegative integer prices and a proper target. Use the audited analysis entry points. Prices differ by run and do not provide universal hardware floors.

The synthetic price generator defer.py needs native Apple MPS and PYTORCH_ENABLE_MPS_FALLBACK=0. The committed prices are the input to the reproducible calculations. Any new price sample belongs in a separate study.

To typeset the Markdown with the local Tectonic cache and STIX Two fonts, run `python3 synthesis/build_paper.py synthesis/MANUSCRIPT.md /tmp/curvature-manuscript.pdf`. The early Boolean-network paper in paper/ is an earlier research direction.
