# Scope of the novelty search

**Conclusion.** We found direct earlier results for the randomized search cost and general covering guarantee. We found no matching statement of the next-support characterization or the restricted verification hardness construction in the sources reviewed. These are candidate results. This is a targeted search across fields, with no claim of priority or exhaustive coverage.

## What was checked

The search used web and arXiv full-text queries, including primary papers in operations research, algorithm analysis, runtime verification, and machine learning. Venue searches also covered OpenReview, PMLR and NeurIPS proceedings. Searches used variations of the following phrases.

| Search family | Closest result or remaining risk |
|---|---|
| Optimal monitoring of anytime algorithms, costly Boolean goals, inspection scheduling, fallible inspections, transient targets, sampling intermittent events | [Monitoring review](MONITORING.md). Persistent attainment explains the deletion baseline. Probabilistic target lifetimes and known event patterns are distinct information models. Look for an equivalent interval-deletion proof under a different objective. |
| Validation frequency, first hitting time, validation cost, nonmonotone early stopping, best policy tracking | Existing work already changes evaluation schedules and treats recrossing as a risk. An ML contribution needs a reason to value exact verification on censored empirical histories. [Prior comparison](../../pace/LITERATURE.md). |
| Fixed solution verification under explorable uncertainty, monotone certificates, adaptive hidden-object search, minimum explanations, submodular cost covering | [Query review](QUERIES.md). Treat the game value, extremal completion principle and generic online factor as prior art. [Implicit hitting sets](https://arxiv.org/abs/1102.1472) already supply the constraint generation framework. |
| Gradient descent, sign changes, moment curves, linear networks and complexity of optimizer verification | [Quadratic reduction and source comparison](QUADRATIC.md). Polynomial sign interpolation dates back at least to 1985. The new question concerns verification of a shared stopping schedule even with fixed-dimensional training. |
| Price intervals and parametric sensitivity, monotone value certificates, uncertain set selection | [Price-boundary comparison](BOUNDARY.md). Combining opposite threshold certificates is established. The specific count of late detections at the limiting rival needs a priority check. |
| Searcher path complexity, minimum time to detection, Set Cover, correlated tests, ordered set cover | [Trummel and Weisinger](https://pubsonline.informs.org/doi/10.1287/opre.34.2.324) already give detection and mean-time hardness for a search path. The distinction to defend is verification of the specific first-hit support schedule with only one ordered set of optional checks. A direct reduction from a known equivalent decision problem could narrow the result. |
| Monotone slope dynamic programming, economic lot sizing, linear envelope optimization | Linear sweeps have a long history in [dynamic lot sizing](https://business.columbia.edu/sites/default/files-efs/pubfiles/4036/federgruen_lotsizing.pdf). The deque is a standard geometric technique. The step that needs scrutiny is the reduction of all schedules to three classes of block inequalities. |

The linked technical reviews distinguish original theorem statements from our deductions. Preprints may change. Some sources provide only abstracts. Indexing, terminology, inaccessible texts and unpublished results limit a negative search. No conclusion depends on a count of search hits.

## What would justify advancing the paper

1. Resolve counterexamples to the block accounting, the separation constraint and the Set Cover reduction before relying on them. Keep failures and revisions public. Verify whether stronger known results subsume the combination.
2. Measure how often the support schedule is actually certifiable, how often the cheap next-support class suffices, and when the general solver fails or becomes expensive. Count noncertifiable starts, fallback work and target choices fixed before evaluation.
3. Compare a simple scan, prefix acquisition, complete continuation and dense monitoring under one resource ledger. Include first-hit discovery, state capture, serialization, memory, replay, solver overhead, and identical-policy timing controls. Compare paired runs on fresh workloads and predefine failure criteria. The offline query model omits these costs.
4. Keep the statistical question separate. Optimality on a particular table cannot certify the best policy for fresh random starts. A future experiment must freeze the training recipe and policy before estimating out-of-sample cost per detection. It must distinguish reducing the cost of collecting a schedule from beating ordinary training.

The current branch of research concerns exact verification for a finite empirical population. A credible negative practical result would bound its applicability. Neither mathematical correctness nor publication quality follows from passing synthetic tests.
