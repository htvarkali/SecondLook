# Can skipping a measurement make training faster?

On the earlier image records, [independent bounds across trees](https://github.com/htvarkali/curvature-research/issues/27#issuecomment-8211797710) could rule out a change in the paid action for 534 of 926 ordinary purchases. Further subdivision increased that to 616. The cost of checking was unknown. Here we use the cheaper first pass and time **actual training to the selected stop**.

[Design](PROTOCOL.md) · [Data and credits](DATA.md) · [Prior work and competing explanations](RELATED.md) · [Decision record](https://github.com/htvarkali/curvature-research/issues/27)

### Calibration

The two tasks recognize 26 classes from printed-letter measurements or speech features. The fixed [calibration](pilot.json) includes 12 separate starts per task. Uninterrupted time covers initialization, monitoring and all 80 updates. The curvature measurement is a component of a separate instrumented run using the same seed. The two runs alternate order after one warm-up per variant. These medians describe calibration and say nothing about savings.

| Input | Progress target | Median uninterrupted time | Median curvature measurement |
|---|---:|---:|---:|
| Letter | 364 / 520 | 54.85 ms | 2.53 ms |
| ISOLET | 477 / 520 | 122.33 ms | 4.96 ms |

### What is being tested

The deployed controller evaluates a frozen forest that may use four new inputs. Each measurement costs four gradient calls. The [implementation](filter.py) represents each tree leaf by a bit, then intersects the masks compatible with the visible features. If the bounds force a single answer, return that paid answer. Otherwise measure as usual. Both filtered and unfiltered models use the same accelerated full-input scorer. Every decision must match an independent replay. Testing speed requires a separate comparison to simply spending those updates on training.

The study records 384 development trajectories, verifies fitted model fingerprints including the delayed control, and evaluates 128 new seeds in eight paired conditions. The [protocol](PROTOCOL.md) sets the decision criteria before fitting. The results directory is populated in two reviewed releases. A model freeze contains development.jsonl, setup.json and lock.json. A full release also contains started.json, timings.jsonl, reference.jsonl, summary.csv, contrasts.csv and REPORT.md.

### Reproduce

From the repository root install the pinned dependencies in extensions/requirements.txt and put the two verified [archives](DATA.md) outside the checkout. Set IMPACT_DATA to that directory. The original environment is an Apple M1 CPU. Timings and setup costs are machine observations. A new run will not duplicate them.

```sh
export PYTHONPATH=.:extensions:src
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s impact -t .
python -B -m impact.pilot "$IMPACT_DATA"
```

To reproduce a complete run in a clean copy of the design revision, run the following stages in order. For an already released checkout use only verify and replay. The replay rebuilds the models and the tables without repeating the timed cohort. The environment fingerprint in the lock must match. No downloads are made by the experiment.

```sh
python -B -m impact.study develop "$IMPACT_DATA"
python -B -m impact.study verify
python -B -m impact.study time "$IMPACT_DATA"
python -B -m impact.study replay
```

### Research after the paper

After the manuscript incorporates the timing results, the next question tests **partial acquisition**. If the cheap features leave ambiguity, can the first pair of directional measurements make the second pair redundant? Compare both orders, retaining fixed actions and failures. Use the same frozen trajectories. Decide the success criterion in [NEXT.md](../frontiers/NEXT.md) before execution. The control line for this first question is exactly `Probe 1 | directions | 2`. A separate review of the question precedes computation and another pair of reviews precedes the evidence release. On that revision, use `python -B -m impact.directions run` then `python -B -m impact.directions replay`. This study counts calls, with no new claim about time. Further [research cycles](../frontiers/README.md) can investigate a synthetic failure case or a different policy capacity. No new training cohort is automatically drawn for significance.
