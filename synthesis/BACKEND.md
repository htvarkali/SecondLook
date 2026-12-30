# Does one large validation batch help both backends?

On a single Apple M1, both devices use the same random weights, 6,000 synthetic inputs and labels for each head. Each backend warms both paths. Six paired blocks alternate which batch size goes first. A full forward pass includes a transfer of the logits to the host, finite checks, prediction and packing. Both use the same host implementation with four PyTorch CPU threads. This differs from the Metal classifier in the [factorial test](CONTROL.md). These are validation timings only. The CPU and integrated GPU share one computer.

| Outputs | Backend | 512 ms | 6,000 ms | Aggregate saving | Faster blocks | Max prediction changes vs first 512 | Max bit changes vs first 512 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 100 | cpu | 562.473 | 546.232 | 2.89% | 5/6 | 0 | 0 |
| 100 | mps | 71.289 | 64.247 | 9.88% | 6/6 | 0 | 0 |
| 200 | cpu | 600.901 | 585.849 | 2.50% | 4/6 | 0 | 0 |
| 200 | mps | 71.368 | 65.340 | 8.45% | 6/6 | 0 | 0 |

For 100 outputs the two 512-image references differ at 0 predicted classes and 0 correctness bits. For 200 outputs the two 512-image references differ at 0 predicted classes and 0 correctness bits. Each head uses just one network initialization and one random panel. Repeated blocks do not count as independent models. Backend comparisons are sensitive to order, contention and thermal history. No timing establishes transfer to a second physical machine.
