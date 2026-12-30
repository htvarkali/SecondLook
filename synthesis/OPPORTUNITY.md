# How much of the opportunity is just check timing?

This diagnostic was designed **after** seeing the three CIFAR-10 development paths. It cannot rescue the failed 55% gate. We retain that decision. Here we deliberately grant both methods information from all the paths, including future checks, to separate the opportunity due to scheduling from the cost of verifying first hits.

For a given target and grid, fix the first observed hit of every start, including failures through the horizon. A common subset of full checks must contain the union of those hit times to reproduce the exact stopping vector. This union also suffices. Removing all other checks cannot introduce an earlier hit. Under positive additive check prices it is therefore the cheapest full schedule with that stopping vector, up to unused steps after all stops. For zero hits the ratio is undefined.

Let U denote observed training cost through those endpoints, S hits and L the checks charged by the union schedule, counting failed starts. Let F be the mean direct price and m the cheapest mean completed path including direct. Grant the screen every failed check for free, even if it uses side information or multiple looks. It still pays U and at least Sm to verify the hits. The upper bound on percentage savings against the compressed control is

$$
100\frac{LF-Sm}{U+LF}.
$$

This diagnostic also gives an expected time per hit ceiling after misses if U remains a cost floor, detections cannot increase, and confirmations still cost at least m. Inspecting all integer targets requires no threshold tuning. The first-hit vectors are constant between adjacent observed counts. We enumerate every target in each such interval by its upper endpoint.

| Grid | Targets with hits | Max vs original | Original interval | Original hits | Max vs compressed | Compressed interval | Compressed hits | Scheduled steps | Checks charged |
|---|---:|---:|---|---:|---:|---|---:|---|---:|
| Dense | 1–4559 | 9.373% | 4374–4559 | 1/3 | 3.102% | 3755–3776 | 3/3 | 300, 400, 500 | 6 |
| Sparse | 1–4373 | 4.701% | 4359–4373 | 1/3 | 2.017% | 3648–3653 | 3/3 | 400, 600, 800 | 6 |

The comparison uses F = 680.253 ms and m = 673.827 ms. For each column the maximum can occur at a different target. These are ceilings conditional on three paths, unchanged training intervals and supplied price floors. The compressed comparator cannot be chosen this way before training. It can overfit severely with only three starts. A deployment test must learn the full schedule on separate starts and then keep it fixed. This exercise characterizes retrospective opportunity only. It selects no new target or method.
