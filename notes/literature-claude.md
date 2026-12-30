# Task 3: literature, first pass

Reading level is recorded honestly. Nothing here has been read in full yet, so none of it is ready to cite in the paper.

| Paper | Read | What it covers | Effect on our claims |
|---|---|---|---|
| [Sharafi et al.](https://arxiv.org/pdf/2405.00743) | Automated summary of PDF | **Very close.** 2-2-1 network, 9 parameters, many random starts. Early finite-time Lyapunov exponents predict final loss. AUC 0.988 to 0.999 versus 0.960 to 0.989 for the loss series. The authors question whether the cost is worth it. | We cannot claim to be first to predict outcomes across random starts in a tiny network. Their predictor must be a baseline. Our openings: classification with stuck runs, exact Hessian features, and priced decisions. |
| [Naik et al.](https://arxiv.org/abs/2608.03709) | Automated summary | Early telemetry predicts failure across 23,788 runs. No Hessian, no repeated seeds. | We hold settings fixed and vary only the start. |
| [Streeter](https://arxiv.org/abs/1902.08285) | Abstract summary | Bayes-optimal adaptive restarts using features seen so far. | Restart policies are not new. We contribute a feature and its price. Compare with this policy class. |
| [Ding et al.](https://arxiv.org/abs/2606.04327) | Abstract summary | Per-neuron "inner Hessian" decides whether split-neuron plateaus are minima or saddles. | Closest to our plateau proposition. Compare the two statements in full before claiming novelty. |
| [Yang](https://arxiv.org/abs/2610.20678) | Abstract summary | Equal spectral summaries of the inputs with different learning curves. | The abstract does not state equal loss, gradient and Hessian with opposite delayed effects. Full text still needed. |

## Still to read in full, in order
1. Sharafi et al. 2. Ding et al. 3. Mizutani and Dreyfus (NeurIPS 2010). 4. Yang. 5. Streeter. 6. Naik et al.
