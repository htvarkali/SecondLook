# When can an early training diagnostic repay its cost?

A device can spend the next few updates measuring its model or training it. We ask when even a perfect measurement could earn back its price, then compare implementable decisions on the same starts. This AI-assisted practice paper builds on [the first image study](../extensions/results/wave-0/README.md). Its original evidence and criteria remain intact.

[Study decisions](https://github.com/htvarkali/curvature-research/issues/26) · [Protocol](PROTOCOL.md) · [Fitted rules](freeze.json) · [Prior art](RELATED.md) · [Manuscript](manuscript/README.md)

## Five contributions under investigation

| Question | Work available | Next decisive check |
|---|---|---|
| Can we rule out useful savings without knowing the baseline ratio? | [Finite-sample argument, inconsistency example, refinement, synthetic comparisons](inference/README.md) | Check coverage and power against strong alternatives. Test the single six-setting claim on new starts. |
| When does waiting change the best attainable saving? | [Exact change in work and avoided fees, 240 historical cases](timing/README.md) | Distinguish a common time, the unattainable pathwise optimum and useful decisions with a partial history. |
| Should we spend the next few updates training? | [Matched decision accounting](policies/README.md) | Compare waiting with buying. Count intervening hits and identify where disagreement hurts. |
| Who should buy information? | [Conditional purchase rule and development records](policies/development.csv) | Hold the reference and cutoff fixed. Include never buy, always buy and wait on every survivor. Look for harm. |
| Does the mechanism transfer? | [Audit of larger external runs](validation/README.md) | Secure repeated fixed settings with independent validation, matched diagnostics and resource measurements. This archive alone cannot establish transfer. |

**Evidence boundary.** Development and retrospective findings motivated the protocol. Only the wave-2 primary test is prospective. The other analyses must be reported even when unhelpful. We credit established reservation-value and evidence-merging results explicitly. The paired nuisance calculation, statistical efficiency, timing identity and learning implications are candidates for scrutiny. We claim no priority.

## Work order

1. Codex prepares the proposed code, fitted decisions and calculations. Claude and Codex independently inspect the identical design on main. A changed design requires new votes.
2. After agreement only, run one local evaluation with reviewed inputs. Replay the outputs from raw records. Both reviewers check the same bytes, including failures, before release.
3. Alternate manuscript assignments and cross-review each change. Preserve all earlier reports. Resolve objections in writing or explain why the required evidence is missing. [Issue 4](https://github.com/htvarkali/curvature-research/issues/4) records exact writing handoffs.
4. Each reviewer assesses the whole paper independently. Require a precise advance over cited work, correct proofs and counterexamples, representative comparisons with simple and strong alternatives, reproducible evidence, calibrated uncertainty, measured resource limits and candid scope. A general performance or deployment claim requires independent task and clock-time measurements. Unresolved central novelty or evidence gaps block readiness. A negative result can be valuable if it changes a decision defensibly. Stop on an unresolved blocker or agreement. Internal approval offers no assurance of venue acceptance.

## Reproduce from the repository root

Use the [image environment](../extensions/requirements.txt) and root requirements. The freeze checks the original machine and package versions to reproduce the fitted rules. Python bytecode caches and downloaded archives are excluded from version control.

```sh
export PYTHONPATH=extensions:src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s diagnostics -t .
python -B -m diagnostics.timing
python -B -m diagnostics.policies
python -B -m diagnostics.fresh verify
python -B -m diagnostics.fresh historical
```

The historical command checks old attempts without publishing a test. The freeze command records development choices only and refuses to replace a different lock. The authorized collector uses the following commands in a clean checkout with the [verified local data](../extensions/DATA.md). The final replay needs the released raw records, with no further training attempts.

```sh
python -B -m diagnostics.fresh run --cache .study/prospective --data .study/data
python -B -m diagnostics.fresh replay
```

The local coordinator is separate from the public research code. It permits one reviewed cohort, uses existing subscription allowances and local CPU, and never submits the work. Apply the pause label on issue 4, 18, 24 or 26 to block new steps at the next check.
