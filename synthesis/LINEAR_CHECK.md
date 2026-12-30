# A finite check on image-linear prices

For every panel size from 4 through 9, enumerate all targets, single failing counts and two- or three-look grids. Charge one unit per image, with no extra fee for a look. Solve the sequential decision exactly using the [rational recursion](spending.py), compare with the best single look, and check the stricter finite-panel bound. All comparisons are rational, including the squared comparison for three looks.

| Looks | Level | Instances | Largest ratio | N, T, K | Grid | General bound |
|---|---:|---:|---:|---|---|---:|
| 2 | 1/100 | 2139 | 1.809524 | 9, 7, 3 | (2, 8) | 1.990000 |
| 2 | 1/4 | 2139 | 1.606061 | 9, 3, 0 | (1, 6) | 1.750000 |
| 3 | 1/100 | 3612 | 1.900952 | 9, 7, 5 | (2, 4, 8) | 2.800000 |
| 3 | 1/4 | 3612 | 1.606061 | 9, 3, 0 | (1, 6, 7) | 2.000000 |

The small panels test the implementation. They cannot quantify the uniform asymptotic gap, establish priority or demonstrate training speed. The [proof](LINEAR.md) covers mixtures and general panel sizes. The witness rows here use only single failing counts.
