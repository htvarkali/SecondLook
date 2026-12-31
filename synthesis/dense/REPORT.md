# Ranking and repair on a dense Covertype classifier

[Protocol](PROTOCOL.md) · [Pilot choices](development/freeze.json) · [Raw records](results) · [Analysis](analysis_dense.py)

24 matched starts under 12 rules produced 288 attempts. Proxy trains a smaller classifier to rank examples before the first dense check. Quota searches for a sampled number of errors outside the previous witness set. Old always inspects the previous witnesses first. Every acceptance requires a full count.

## Prespecified decisions

| Test | Passed |
| --- | ---: |
| Eligibility | yes |
| Proxy vs Full and Uniform | no |
| Proxy vs all eight full-grid controls | no |
| Proxy vs all eleven controls, including delayed schedules | no |
| Quota vs Old | no |

Eligibility requires at least 20 Full hits, zero observed prediction differences or invalid acceptances in any arm, and first-hit agreement with Full for Fixed, Move, Old, Quota and Proxy. Each win requires eligibility, at least 3% savings per verified hit and a positive lower interval endpoint against every listed control. The full-grid comparison adds Single, Margin, Fixed, Move, Old and Quota to Full and Uniform. The last Proxy test also includes Late, Schedule and Late Move.

## Costs and hits

Total charged time includes failed starts. Divide by verified successes for ms/hit. Divide the same numerator by successes at the original Full crossing for ms/first. A dash marks an undefined result. The four components are ms per verified hit.

| Rule | Hits | First | Setup | Train | Check | Order | ms/hit | ms/first |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 24 | 24 | 8.47 | 196.47 | 108.56 | 0.00 | 313.49 | 313.49 |
| Late | 24 | 0 | 8.49 | 268.06 | 80.99 | 0.00 | 357.54 | — |
| Schedule | 20 | 5 | 10.29 | 334.99 | 107.14 | 0.00 | 452.42 | 1809.69 |
| Uniform | 24 | 24 | 11.50 | 190.50 | 92.00 | 0.76 | 294.76 | 294.76 |
| Single | 24 | 24 | 9.26 | 201.71 | 102.11 | 1.10 | 314.18 | 314.18 |
| Margin | 24 | 24 | 11.45 | 197.55 | 100.93 | 1.07 | 311.00 | 311.00 |
| Fixed | 24 | 24 | 8.46 | 190.37 | 103.79 | 0.94 | 303.55 | 303.55 |
| Move | 24 | 24 | 8.31 | 190.71 | 105.81 | 0.66 | 305.49 | 305.49 |
| Late Move | 24 | 0 | 8.59 | 270.51 | 79.79 | 0.32 | 359.22 | — |
| Old | 24 | 24 | 8.70 | 195.63 | 115.97 | 0.02 | 320.31 | 320.31 |
| Quota | 24 | 24 | 8.54 | 191.20 | 112.14 | 0.02 | 311.90 | 311.90 |
| Proxy | 24 | 24 | 8.51 | 196.16 | 93.55 | 24.33 | 322.54 | 322.54 |

Setup includes model initialization and the allocated table share. Train includes the tail of a failed schedule. Order includes proxy training, proxy inference, initial shuffling, sorting, packing and witness updates outside the read loop. Check includes the per-check shuffles, quota draws and indexed reads for Old or Quota as applicable. Loading, pilot fitting, warm-up, offline audit and storage are excluded.

Table construction is already charged above. Each rule pays for its table once across 24 starts. The mean share below is per start.

| Rule | Build (ms) | Mean share (ms) |
| --- | ---: | ---: |
| Uniform | 72.1101 | 3.0046 |
| Single | 21.0053 | 0.8752 |
| Margin | 69.9117 | 2.9130 |
| Quota | 3.0680 | 0.1278 |

### Decision audit

Late counts successes after the first hit. Lost counts Full hits never recovered. Delay sums additional updates for late successes. Wrong counts erroneous early rejections, Flips counts observed prediction differences and Invalid counts unverified acceptances. Items/hit counts dense validation examples scored per verified hit. Proxy inference is charged separately in Order.

| Rule | Late | Lost | Delay | Wrong | Flips | Invalid | Items/hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | 0 | 0 | 0 | 0 | 0 | 0 | 23552.00 |
| Late | 24 | 0 | 672 | 0 | 0 | 0 | 17408.00 |
| Schedule | 15 | 4 | 296 | 0 | 0 | 0 | 23347.20 |
| Uniform | 0 | 0 | 0 | 0 | 0 | 0 | 19328.00 |
| Single | 0 | 0 | 0 | 0 | 0 | 0 | 21760.00 |
| Margin | 0 | 0 | 0 | 0 | 0 | 0 | 21504.00 |
| Fixed | 0 | 0 | 0 | 0 | 0 | 0 | 22272.00 |
| Move | 0 | 0 | 0 | 0 | 0 | 0 | 22272.00 |
| Late Move | 24 | 0 | 672 | 0 | 0 | 0 | 17408.00 |
| Old | 0 | 0 | 0 | 0 | 0 | 0 | 23115.08 |
| Quota | 0 | 0 | 0 | 0 | 0 | 0 | 23115.08 |
| Proxy | 0 | 0 | 0 | 0 | 0 | 0 | 18773.33 |

### Turnover on failed checks

After the first check, count a cap violation when more than 128 previously observed witnesses are correct at a currently failing checkpoint. Each rule carries its own witness history. Quota implements a chunked version of the [unit-price policy](../scale/REPAIR.md). The theorem assumes a known cap, individual reads and a promised failure. Timing includes complete successes.

| Rule | Failing transitions | Above cap | Above cap (%) |
| --- | ---: | ---: | ---: |
| Old | 9 | 9 | 100.00 |
| Quota | 9 | 9 | 100.00 |

## Paired comparisons

Positive percentages favor the first rule. Savings equal 100 times one minus the ratio of the two costs per credited hit. Lower and Upper are paired 99.8% percentile endpoints over 20,000 draws of complete matched starts. The two blocks each contain twelve starts. Undefined counts draws excluded because either rule had zero credited hits. The intervals describe variation conditional on this panel, device and table allocation. They do not guarantee simultaneous coverage.

### Credit any verified hit

| Comparison | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Proxy vs Full | -2.89 | -14.28 | 4.98 | -4.41 | -1.55 | 0 |
| Proxy vs Late | 9.79 | -0.91 | 20.90 | 17.17 | 1.93 | 0 |
| Proxy vs Schedule | 28.71 | 0.40 | 57.08 | 32.62 | 24.78 | 0 |
| Proxy vs Uniform | -9.43 | -18.94 | -1.54 | -8.73 | -10.06 | 0 |
| Proxy vs Single | -2.66 | -10.38 | 4.02 | -6.22 | 0.35 | 0 |
| Proxy vs Margin | -3.71 | -14.80 | 3.54 | -4.95 | -2.62 | 0 |
| Proxy vs Fixed | -6.26 | -16.74 | 1.42 | -7.76 | -4.94 | 0 |
| Proxy vs Move | -5.58 | -17.22 | 2.27 | -7.12 | -4.23 | 0 |
| Proxy vs Late Move | 10.21 | -0.90 | 20.53 | 15.99 | 4.28 | 0 |
| Proxy vs Old | -0.70 | -14.01 | 9.24 | -4.19 | 2.25 | 0 |
| Proxy vs Quota | -3.41 | -15.07 | 4.17 | -5.69 | -1.45 | 0 |
| Quota vs Old | 2.63 | -2.65 | 7.76 | 1.42 | 3.65 | 0 |

### Credit the original first hit only

| Comparison | Saving (%) | Lower | Upper | Block 1 | Block 2 | Undefined |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Proxy vs Full | -2.89 | -14.28 | 4.98 | -4.41 | -1.55 | 0 |
| Proxy vs Late | — | — | — | — | — | 20000 |
| Proxy vs Schedule | 82.18 | 53.29 | 96.87 | 86.52 | 77.43 | 75 |
| Proxy vs Uniform | -9.43 | -18.94 | -1.54 | -8.73 | -10.06 | 0 |
| Proxy vs Single | -2.66 | -10.38 | 4.02 | -6.22 | 0.35 | 0 |
| Proxy vs Margin | -3.71 | -14.80 | 3.54 | -4.95 | -2.62 | 0 |
| Proxy vs Fixed | -6.26 | -16.74 | 1.42 | -7.76 | -4.94 | 0 |
| Proxy vs Move | -5.58 | -17.22 | 2.27 | -7.12 | -4.23 | 0 |
| Proxy vs Late Move | — | — | — | — | — | 20000 |
| Proxy vs Old | -0.70 | -14.01 | 9.24 | -4.19 | 2.25 | 0 |
| Proxy vs Quota | -3.41 | -15.07 | 4.17 | -5.69 | -1.45 | 0 |
| Quota vs Old | 2.63 | -2.65 | 7.76 | 1.42 | 3.65 | 0 |

## Pilot and scope

The 54–1024–1024–7 classifier has 1,113,095 parameters. Its selected SGD rate was 0.08. The target was 8,746 correct out of 12,288 (71.18%). Rejection requires 3,543 observed errors. Late starts at update 96. Schedule checks updates 72, 96.

Pilot elapsed time was 33.80 seconds from the development session timestamp to the freeze timestamp, including warm-up and selection. Eight pilot trajectories at update 120 determined the target. The evaluation uses different starts and a separate panel.

The evaluation started at 2026-12-31T09:16:59.880190+00:00 on an Apple M1 CPU (Darwin arm64, Python 3.12.4, PyTorch 2.16.0, NumPy 2.6.0, 1 PyTorch thread). This measures time to an early threshold on a random split of spatially related rows. It does not establish time to convergence or performance in a new geographic region.
