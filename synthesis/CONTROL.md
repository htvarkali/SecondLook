# Does the residual baseline also benefit from packing?

Engineering diagnostic only. On synthetic inputs, measure the same residual architecture with stock and packed AdamW, each combined with full validation in 512-image chunks or one 6,000-image batch. Every attempt performs 30 updates and three full validations. No rejection, early stopping, learning target or real benchmark examples. The clock includes initialization, optimizer setup, training and the three full checks. It excludes data creation and the final digest audit.

| Outputs | Optimizer and validation batch | Mean ms | Paired aggregate saving vs native 512 | Blocks faster |
|---|---|---:|---:|---:|
| 100 | native512 | 339.461 | 0.00% | 0/8 |
| 100 | native6000 | 326.183 | 3.91% | 7/8 |
| 100 | packed512 | 336.104 | 0.99% | 5/8 |
| 100 | packed6000 | 316.366 | 6.80% | 8/8 |
| 200 | native512 | 345.157 | 0.00% | 0/8 |
| 200 | native6000 | 324.120 | 6.09% | 8/8 |
| 200 | packed512 | 340.793 | 1.26% | 6/8 |
| 200 | packed6000 | 319.358 | 7.47% | 8/8 |

Each width had one warm-up per arm and eight timed blocks. The order rotates in both directions, placing every method twice in each position. Each block matches initialization, labels and inputs. The terminal parameter bytes and packed correctness vectors agree across all four methods. The separate synthetic parity check also tested parameters and both AdamW moments after each of 20 updates.

These timings are specific to a high validation frequency and one device. Agreement on synthetic data cannot establish parity on other checkpoints. The next live trial would need a separately frozen implementation, equivalent optimization in the screening arms, real validation decisions and end-to-end measurements. No saving here can be added to, or subtracted from, an earlier live result.
