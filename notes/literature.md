# Literature

| Paper | What it shows | Read in full? |
|---|---|---|
| [Predicting DNN Training Outcomes from Early Training Telemetry](https://arxiv.org/abs/2608.03709) | Early loss, accuracy, gradient and weight signals predict outcomes and failure. No curvature or repeated seeds reported. | No, summary only |
| [The Break-Even Point](https://arxiv.org/abs/2002.09572) | Early training shapes later curvature | No |
| [Gradient Descent at the Edge of Stability](https://arxiv.org/abs/2103.00065) | Sharpness rises to about 2/learning rate | No |
| [The Shape of the Error Surfaces of some simple Neural Networks](https://liacs.leidenuniv.nl/assets/PDF/TechRep/tr95-19.pdf) | Analyzes XOR error surfaces and local minima | No |
| [Which functions do neural networks get wrong?](https://arxiv.org/abs/2612.44259) | Survey of small networks on Boolean functions | No |

## Curvature and intervention review

The [proposal](curvature/RESEARCH.md#where-the-literature-leaves-room) compares these papers with the proposed study. The entries summarize relevant sections or abstracts. Priority remains unverified.

| Sources | Relevant findings |
|---|---|
| [Mizutani & Dreyfus, NeurIPS 2010, §3](https://proceedings.neurips.cc/paper_files/paper/2010/file/a9b7ba70783b617e9998dc4dd82eb3c5-Paper.pdf#page=6) and [Yang et al., 2025](https://arxiv.org/abs/2501.08341) | Negative curvature and singularities in the nine-parameter XOR setting, along with analyses of its convergence landscape. |
| [Sharafi et al., 2025, §VI and Table I](https://arxiv.org/pdf/2405.00743#page=9) | Early dynamical measures predict high final regression loss across initializations in a small three-layer network. |
| [Naik et al., 2026 preprint](https://arxiv.org/abs/2608.03709) | Large-scale prediction from early telemetry across configurations. |
| [Liu et al., NeurIPS 2019](https://proceedings.neurips.cc/paper/2019/hash/3a01fc0853ebeba94fde4d1cc6fb842a-Abstract.html), [Dixit et al.](https://arxiv.org/abs/2101.02625) and [Ding et al., 2026 preprint](https://arxiv.org/abs/2606.04327) | Neuron splitting, saddle escape, and curvature on stationary plateaus. |
| [Wu et al., ICLR 2018](https://arxiv.org/abs/1803.02021) and [Metz et al., ICML 2019](https://proceedings.mlr.press/v97/metz19a.html) | Short-horizon bias and difficulties differentiating through optimization. |
| [Altıntaş et al., ICML 2025](https://proceedings.mlr.press/v267/altintas25a.html) and [Kwag et al., 2026 preprint](https://arxiv.org/abs/2606.04212) | Early perturbations can separate training trajectories. Matched branches can test directional effects. |
| [Liu & Li, 2026 preprint](https://arxiv.org/abs/2608.19762) and [Guo, 2026 preprint](https://arxiv.org/abs/2608.24593) | Delayed first-order effects via optimizer state and short-horizon decisions. |
| [Yang, 2026 preprint](https://arxiv.org/abs/2610.20678) | Spectral indistinguishability, scalar learning curves and active queries for quadratic networks. |
| [Barak et al., NeurIPS 2022](https://arxiv.org/abs/2207.08799) and [Anandkumar & Ge, COLT 2016](https://proceedings.mlr.press/v49/anandkumar16.html) | Hidden progress on parity and limits of low-order information at degenerate points. |
| [Streeter, 2019](https://arxiv.org/abs/1902.08285) and [LiveTrainBench, 2026 preprint](https://arxiv.org/abs/2612.44999) | Adaptive restarts and fixed-budget online supervision with replay. |
