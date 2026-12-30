# When could a better prediction change a training decision?

An early prediction can be accurate while buying it wastes work. A training attempt may be close enough to its target that continuing for one monitor interval buys both progress and new information. Even a perfect forecast may fail to save enough to cover its acquisition cost. We ask whether one can rule out an economically meaningful saving with uncertainty about the cost of the unpaid reference itself.

Our approach records each first hit together with the decision that a fixed reference would have made on that attempt. We eliminate the unknown reference price through a search over a compact interval and bound the resulting statistic using endpoint calculations. [The statistical argument](../inference/README.md) states the assumptions, gives a failure case for a fixed grid and proposes a refinement. The underlying reservation-value identity and the aggregation across settings have [direct precedents](../RELATED.md).

The claim under test concerns paying on every survivor at a specified checkpoint. Selective acquisition and training to a later decision can operate outside that contract. The comparison between them is a separate empirical question.
