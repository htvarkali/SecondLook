# When can censored training logs certify a validation schedule?

A training trajectory may cross a target, fall back below it, then recover. A log stopped at the first crossing hides which later checks would succeed. Given only first crossings and a few named later outcomes, can we prove that the schedule checking every distinct first crossing minimizes modeled work per detection among **all fixed schedules**, however the hidden cells turn out?

**Development research under internal review.** The central candidate contribution is a change in the complexity of this verification problem depending on where misses can be revealed. The earlier [timing study](../../pace/results/REPORT.md) failed its joint speed criterion. These offline results leave that verdict intact.

## Main claims to challenge

| Known information | Result proposed here | Scope |
|---|---|---|
| Misses only at the next distinct first-hit time or horizon | [Linear verification and minimum disclosure count in this family](RUNS.md) | Irregular grids, arbitrary multiplicities, lost detections. One sweep after preprocessing. |
| Misses at arbitrary later checks | [A coNP-completeness proof by reduction from Set Cover](HARDNESS.md) | Even with unit prices, consecutive times and every path hitting. Concerns verification of a given disclosure set. |
| Gradient descent on a strongly convex quadratic | [A shared eight-dimensional example](QUADRATIC.md) | The hard schedules occur even as training loss decreases. Uses deliberately constructed initial vectors and one validation example. |
| Few disclosed misses per column or short disclosure lag | [Exact search over sets of surviving paths](SEPARATION.md) | Exponential in the smaller of those two parameters. Each winning rival yields a necessary constraint with at most one cell per path. |
| Unknown relative cost of validating | [Exactly certify the full price range](BOUNDARY.md) | Requires both successes and misses on these two fitting logs. The minimum is 9 and 19 cells. |
| A saved state can be resumed to reveal a prefix | [Costed acquisition and two baselines](PREFIX.md) | Additional modeled work only. A cheaper certificate does not establish faster training. |

A strict local minimum under single deletions can lose to deleting two checks. Even testing every consecutive deletion can fail once reports are allowed farther from the first hit. The [counterexamples](RUNS.md) explain both boundary conditions. The restricted theorem computes a minimum within its allowed family. General minimality needs a matching lower bound or the unrestricted solver.

## Prior work changes the claim

The original [disclosure formula](README.md) depends on local spacing assumptions. Its [search corollary](SEARCH.md) specializes [Lidbetter’s single-look search game](https://doi.org/10.1137/120893938). The original interior proof also certifies total work. The [terminal extension](MONITORING.md) gives a case where the ratio changes the answer.

- [Monitoring and detection](MONITORING.md) covers costly goal checks, fallible monitoring, nonmonotone validation and an extension of the original formula.
- [Certificates and search](QUERIES.md) identifies direct precedents for the minimax formula, verification, hitting sets and online covering.
- [Search record and open objections](SCOPE.md) separates the new candidates from standard proof techniques.
- [Independent internal review](REVIEW.md) records the status of the additional proof check.

## What changed after the first internal review

[Claude’s audit](REVIEW.md) suggested two adversarial tests and observed that the numerical bounds in the reduction also yield strong hardness. Codex added the [negative Set Cover case](test_hardness.py) with horizon 177 and [two blocks with intervening grid gaps](test_runs.py) covering every one of 512 schedules. Both checks passed. The [price-interval analysis](BOUNDARY.md) came after the initial review. See the [review log](REVIEW.md) for its scope.

The [subsequent quadratic review](REVIEW.md) identified a necessary finite-horizon qualification. Codex corrected the statement and ran [the requested floating-point stress test](PRECISION.md). Binary64 changed decisions on some longer constructions. A fixed-point representation preserves the signs under the stated arithmetic assumptions.

## Reproduction

From the repository root use Python 3.10 or newer. No new training, downloads or third-party packages are required.

```sh
python3 -B -m unittest discover -s notes/validation -p 'test_*.py' -v
python3 -B notes/validation/replay.py pace/results
python3 -B notes/validation/price_replay.py pace/results
python3 -B notes/validation/precision.py
python3 -B notes/validation/minimal.py pace/results
python3 -B notes/validation/toy_witness.py
```

[The replay](replay.py) uses only the 64 fitting paths per task and the recorded price inputs. The tests include direct schedule enumeration, all-completion checks, unrestricted minimum search, the geometric sweep against its quadratic counterpart, and the complexity reduction on small instances. [Results and break-even calculations](PREFIX.md) are descriptive. The input price model assumes passive validation, uniform prices and exact resumability. It leaves checkpoint retention and solver overhead unmeasured.
