# What recent papers imply for this study

[18 conference comparisons](CONFERENCES.md) · [15 journal comparisons](JOURNALS.md) · [Title screen](catalog.json) · [Matching records](shortlist.tsv) · [Next experiment](../readcost/PROTOCOL.md)

**Research question.** When does conditioning the next batch size on a partially observed validation count justify another device wait? Can a policy that protects the first passing checkpoint approach the best possible trade-off between predicted work, number of reads and missed hits?

## Coverage

The public 2026 catalogs were retrieved on December 30, 2026. The first pass searched titles. The two comparison notes draw on selected sections or abstracts of 33 papers, including targeted additions. These are judgments about relevant work. They are neither a systematic review of the entire literature nor a model of editorial decisions.

| Catalog | Records screened | Distinct normalized titles within venue | Title matches | Closer comparisons |
|---|---:|---:|---:|---:|
| [NeurIPS](https://neurips.cc/static/virtual/data/neurips-2026-orals-posters.json) | 8,992 | 8,864 | 56 | 6 |
| [ICML](https://icml.cc/static/virtual/data/icml-2026-orals-posters.json) | 6,500 | 6,356 | 33 | 7 |
| [ICLR](https://iclr.cc/static/virtual/data/iclr-2026-orals-posters.json) | 5,576 | 5,353 | 37 | 5 |
| [TMLR](https://jmlr.org/tmlr/papers/) | 2,178 | 2,178 | 11 | 8 |
| [JMLR, volume 27](https://jmlr.org/papers/v27/) | 291 | 291 | 1 | 7 |
| **Total** | **23,537** | **23,042** | **138** | **33** |

The [script](catalog.py) keeps accepted main-conference and NeurIPS Evaluations and Datasets listings, omitting position papers, invited talks, workshop and journal cross-listings. It takes 2026 entries from TMLR and volume 27 entries from JMLR. It deduplicates by normalized title within a venue. Multiple presentations can represent one paper. Catalog coverage can change. Search patterns for testing, training monitoring and evaluation are explicit. A lexical hit may be irrelevant and relevant papers can use different language. We deliberately supplemented title matches with related papers, particularly at JMLR. The 33 comparisons cover 30 papers inspected at section level and three via abstracts. Titles alone do not support technical claims.

Rebuild a fresh snapshot with Python 3.12. The program writes source fingerprints, counts and candidate links. Source HTML and papers stay outside the repository. Changes upstream can affect the result.

```sh
python -B review2026/catalog.py /tmp/validation-catalog /tmp/validation-review --fetch
```

## Consequences for the work

1. **Narrow the mathematical claim.** [Kalman and Moscovich](https://arxiv.org/abs/2606.15237) already optimize stopping on binary votes with disagreement constraints. [Time-sensitive anytime-valid testing](https://arxiv.org/abs/2605.06521) studies decision rules with time-dependent rewards. A new application of dynamic programming alone is insufficient evidence of originality. The [candidate result](../readcost/CAP.md) addresses variable jumps, failure of a target-only check under unrestricted jumps, a sufficient condition for all passing totals, and a computable upper bound even without that condition. The [commitment bound](../readcost/SEPARATION.md) asks whether every fixed order loses value even with unrestricted stopping. Historical priority remains open.
2. **Try to disprove the gain from choosing the next read.** A fixed subset with mandatory rejection is weaker than a fixed subset allowed to decline a rejection or finish. Add the latter, allow it to inspect a stage with no rejection, and report an optimistic hindsight choice. Keep the original decision untouched. Check the optimum independently using an occupation-measure linear program on small panels.
3. **Separate inference savings and speed.** A shortcut needs to cover the time spent selecting it, shuffling, reading results and recovering from mistakes. [Efficient benchmarking via regression](https://neurips.cc/virtual/2026/poster/139637) motivates checking inexpensive alternatives. [No Train No Gain](https://proceedings.neurips.cc/paper_files/paper/2023/file/51f3d6252706100325ddc435ba0ade0e-Paper-Conference.pdf) discusses timing variability. Measure a fresh, paired wall-clock comparison against equally optimized full validation. Report calibration separately and show the effect of leaving out time blocks.
4. **Challenge transfer.** Test unchanged decisions on a second architecture. Distinguish a loss of signal near the target from an implementation bottleneck. Require additional evidence on mature accuracy thresholds, more hardware and less correlated panels before generalizing. The current practice project has one device and an exploratory transfer arm.

The most informative negative result would be a small optimality gap in the model alongside weak live performance. It would shift effort toward measuring model misspecification, finding better side information, or reducing the cost of waiting. It would not establish impossibility for screens using other information or for other machines.
