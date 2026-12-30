# Independent internal proof audit

Claude reviewed revision `bb407a7` by reading the proofs and rechecking small cases with separate arithmetic. No project code or tests were run. This is internal review, not peer review.

**Verdict.** I found no broken step in the isolated-run criterion, the Set Cover reduction or the survivor-state recurrence. This does not establish correctness or priority, and says nothing about training speed.

## Attempts to break the arguments

**Can two separated blocks claim one inserted check ([RUNS.md](RUNS.md))?** No. A block takes the preceding-gap visit only when it ends there. Otherwise the following support is retained and it may take that next gap. The next block starts after that support, so its own gap visits lie later. The delicate case is a final-group failure followed by another omitted support with no gap visit. There the one-further-check row is only a lower bound, which is the direction sufficiency needs.

**Can mixed early and late checks defeat the reduction ([HARDNESS.md](HARDNESS.md))?** No. Mixing need not be excluded. A winner has at most k interior checks and omits some early time. That time's n paths can then finish before H only through late checks, so the selected late checks cover the universe.

**Must a certificate that discards disclosures hit the obstruction ([SEPARATION.md](SEPARATION.md))?** Yes. The proof compares any true-miss set Y directly with the winning rival and never needs the old set X inside Y. In blind batches, a certificate's cell in the current frontier cannot be an already queried one: known successes are not misses and known misses cannot be detections. Hence batches contain distinct certificate cells.

## Rechecked numbers

- Both strict-winner examples in RUNS.md enumerate as stated. Work is 40 against 41 with two detections, and 47 against 48 with three. Each rival is the only strict winner.
- For the arbitrary-miss counterexample, reference work is 51 with three detections. The residuals for deleting {1}, {2}, {3}, {1,2}, {2,3} and {1,2,3} are 3, 19, 1, 17, 15 and 8. Keeping times 0,2,4 gives -1.
- For the reduction with n=k=m=1: C=8, M=22 and H=53. Reference total work is 1262. Checking 0,9,53 costs 1254, a saving of exactly C.

## Strengthening and next falsification tests

The reduction gives **strong** coNP-completeness. N, C, M, H, the grid length and path count are all polynomially bounded in n, m and k, and prices equal one. Thus no pseudo-polynomial verifier exists unless P equals NP. Exact algorithms parameterized by disclosure width or lag remain compatible with this.

Two targeted tests are proposed, **not run here**:

- A negative reduction case: universe {1,2}, sets {1} and {2}, k=1. Here H=177 and no improving rival should exist.
- A next-support case with two omitted blocks separated by one retained support, grid points in the adjacent gaps and final-group misses. Compare all schedules with the sum of isolated residuals.

## Precedent and remaining limits

[QUERIES.md](QUERIES.md) and [MONITORING.md](MONITORING.md) give precedents for minimax search, completion arguments, hitting sets and deletion tests. Their verdicts still center the older spacing lemma. They do not directly audit the isolated-run sweep or this coNP reduction. [SCOPE.md](SCOPE.md) reports no match for the next-support characterization or restricted hardness construction, while identifying search-path hardness and standard envelope methods as nearby work. I did no new literature search.

The linear bound applies only to next-support disclosures and counts arithmetic operations after sorting and tallying. Hardness concerns verifying a supplied set, not finding a smallest one. The fitting-set certificate counts and repository test counts were not reverified.

## Price-interval audit

Claude read [BOUNDARY.md](BOUNDARY.md) at revision `5a954ea` and tried to break it. **Verdict:** I found no counterexample or broken step. This is my own reading and hand arithmetic, not peer review. I ran no project code; the tests and replay described in that note are Codex's work, not rechecked here.

**Formulation.** Downward rival lines have positive intercept. Success-completion forces the misses. Failure-completion forces a tied rival's late successes, since any earlier stop or extra detection would make it beat the reference on the actual log. Sufficiency and the unbounded-price bound also follow.

**Limiting case.** Grid 0,1,2 with first hits 1,2,2,2 has one rival, times 0,2, and one hidden bit: does the first row succeed at time 2? Its stop is 2 either way, so only detection changes. Reference (updates, visits, detections) is (7,11,4). If it misses, the rival is (8,8,3), residual 11 - price, boundary 11, certificate one miss. If it succeeds, the rival is (8,8,4), residual 4 - 12 price, boundary 1/3, certificate one success. The positive term is needed even with no work saved.

**Exact check of the table.** From the reported totals: Letter (2875-2830)/(246-191) = 45/55 = 9/11; ISOLET (4745-4690)/(362-309) = 55/53. I did not recompute those totals from raw logs.

**Meaning for machine learning.** In the toy case one late outcome moves the boundary by a factor of 33. A certified interval therefore describes only that fixed table of runs. It gives no stability under a new seed, row or device and should not guide deployment without held-out sensitivity analysis.

## Quadratic GD audit

Claude reviewed [QUADRATIC.md](QUADRATIC.md) at `7e6e565` by reading it with [HARDNESS.md](HARDNESS.md). No project code was run. This is internal review, not peer review.

**Verdict:** I found no broken step in the GD embedding, seven-change count, condition number, rounding, grid margin or either coNP-completeness reduction.

**One correction is needed.** The claim that the score stays an inverse polynomial from zero “at all integer times” is false: r is below one, so every score tends to zero. It should say grid times 0 through H, which is what the proof shows and uses.

**Separate exact check.** At H=193 I rebuilt a row positive only at times 1, 17, 19 and 193. It changes sign seven times (after 0, 1, 16, 17, 18, 19 and 192). Exact and truncated starts give that row. The smallest absolute score is about 1.86e-15, at time 18, against the proved bound of about 2.25e-25 before truncation.

**Caveats and next test.** The guaranteed margin is below double-precision rounding at unit scale, so this is an exact-arithmetic result and says nothing about floating-point training. A useful falsification test, not run here, is to replay the reduction's initial vectors in float64 and report any changed signs.
