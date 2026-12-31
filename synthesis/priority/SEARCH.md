# Development search

The [optimizer](search.py) receives the error indicators of all eligible development checks through the first hit or the horizon, an independent priority ranking, the target, measured prices in nanoseconds and a seed from the study driver. Each check has equal weight. A true bit means an error. This is a cost prediction on a fixed development sample.

## Candidates

The census size A ranges over 0, 256, 512, 1,024, 1,536, 2,048, 3,072 and 4,096. Uniform policies use only zero. Priority policies can also choose zero. A look is a cumulative prefix length strictly larger than A from 1,024 through 11,264 in multiples of 1,024. The single-look families use one prefix. The multistage families include every increasing list of one, two or three prefixes. Every positive integer split of 10 per mille among the looks is tested. Two- and three-look lists try both choices of the abandonment flag. Single looks set it to false. There are 71,717 distinct candidates, including 12,881 uniform policies.

## Paired simulation

Draw 32 independent permutations of all 12,288 IDs using NumPy PCG64 with the supplied seed. For each candidate remove its census IDs from each permutation without changing the remaining order. Reuse these same draws across all checks and candidates. This estimates the mean cost through the archived first hit. It does not simulate independent deployments or estimate uncertainty across starts.

Let c be the observed census errors, E the number of errors allowed, M the complement size and K the smaller of E−c and M. At each prefix let n be the number of complement items seen and x their cumulative errors. Reject if c exceeds E or if the hypergeometric upper tail at x for K errors in M and n draws is at most the look's allocation. Otherwise complete the panel after the last look, or earlier if abandonment is enabled and xM ≤ Kn. All other cases proceed to the next look.

Charge the measured price of each incremental chunk, including any unscreened suffix. A simulated rejection of a passing panel pays for immediate completion of the entire suffix. Count those images too. Predictions exclude training, ranking, reordering and any cost after a missed hit. The selected policy in each family minimizes mean predicted nanoseconds per check. Resolve exact ties by fewer looks, smaller census, lexicographically earlier prefix lengths, lexicographically smaller allocations and finally abandonment disabled.

## Exact boundaries

For k errors let D count the possible sets of error locations, h the placements with at least the current cutoff x sampled errors, and b the placements with x−1. At k = 0 start with D = b = x = 1 and h = 0. Adding an error to any unoccupied position counts every new set k+1 times. Only the placements with x−1 sampled errors can enter the upper tail. Thus the new tail count at the old cutoff is

$$h' = [h(M-k) + b(n-x+1)]/(k+1).$$

The cutoff stays fixed or increases by one because the sample count gains at most one error. Compare the new tail against the updated denominator with integer cross-products. The implementation updates b with adjacent binomial ratios and subtracts the new boundary mass when the cutoff increases. A cutoff of n+1 makes rejection impossible. The [tests](test_search.py) compare this recurrence with direct enumeration of sampled subsets and independently recompute policy costs on small synthetic panels.
