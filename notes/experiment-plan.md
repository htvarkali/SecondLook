# Experiment plan (draft until task 2 is merged)

- **Networks:** XOR 2-2-1, 2-3-1, 2-4-1; 3-bit parity 3-3-1, 3-4-1. Sigmoid units.
- **Training:** mean squared error, full batch, 20,000 steps, learning rate 1, starts uniform in [-1, 1].
- **Failure:** final loss at or above 0.01.
- **Adjusting:** if a setup fails under 10% or over 90% in task 1, change only the learning rate or starting range. If many failed runs are still improving at the end, extend the step limit for that setup.
- **Runs:** 1,000 training and 1,000 separate test runs per setup, with recorded seeds that do not overlap the pilot's.
- **Features:** log loss, log gradient norm, two smallest eigenvalues, largest eigenvalue, trace, at 11 evenly spaced checkpoints up to step 300.
- **Predictor:** random forest, 400 trees, minimum leaf size 3.
- **Test A:** refit on each setup, then score on its test runs.
- **Test B:** apply the 2-2-1 XOR predictor with no refitting.
- **Main measure:** ROC-AUC gain over loss + gradient norm, with a 95% bootstrap interval. Success means the interval is above zero.
- **Cost:** wall-clock time and gradient-equivalent cost including the Hessian, compared with watching loss and gradient for longer.
