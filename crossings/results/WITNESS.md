# One later miss changes the verdict

**Exploratory follow-up.** These are the 16 plain CIFAR-10 starts in [paths.jsonl](paths.jsonl) (SHA-256 prefix `517183c5e97bb035`), seeds 84000–84015. The 400/1,000 target was prespecified. This example was chosen after inspecting results. A checkpoint index represents ten optimizer steps.

On panel A, seed 84009 first reaches 401 correct at index 14, then scores 383 and 378. Seeds 84001 and 84012 first hit at 15 with 401 and 400, then both fall to 374. Seeds 84004 and 84015 first hit at 16. Eleven starts never hit. These counts agree with the stored correctness bits.

Let $x,y$ indicate disclosure of 84009’s misses at 15 and 16 respectively. Let $z$ count the disclosed misses at 16 from 84001 and 84012. These four cells exhaust the post-hit outcomes. Only $y$ lies beyond the next distinct support visit.

## Four schedules suffice

For any disclosures, fill every remaining post-hit cell with success. This gives each rival its best possible cost per detection. The reference checks both interior first-hit times and is unchanged. No start can hit before 14, so removing any selected checks 1–13 strictly saves work at positive prices without changing detections. All schedules retain 0 and 16.

| Interior checks | Training intervals $U$ | Visits $V$ | Detections $S$ |
|---|---:|---:|---:|
| None | 256 | 32 | $5-y-z$ |
| 14 | 254 | 47 | $5-z$ |
| 15 | $253+x$ | $45+x$ | $5-xy$ |
| 14 and 15 | 252 | 60 | 5 |

For interval and validation prices $(a,v)=(34915480,10648854)$, let $p=v/a=5324427/17457740$. A rival wins exactly when $G=5(U+pV)-S(252+60p)<0$.

If $z=0$, checking 14 alone gives $10-65p<0$. If $xy=0$, checking 15 alone gives either $5-75p<0$ or $10-70p<0$. Hence both 84009 misses and at least one other miss are necessary. For $x=y=z=1$ the three rival gaps are $524-20p$, $262-5p$ and $262-10p$, all positive. **Exactly two minimum triples** suffice, differing only in which of 84001 and 84012 supplies the last miss.

## Size and scope of the discrepancy

The largest relative validation price in interval units preserving reference optimality is $1/15$ under persistence and $1/7$ with all next-support misses. Either triple and the complete table give $131/5$, a gap of $912/35$ above the next-support limit. The 15-only rival still ties at that boundary when the fourth miss is added.

At the recorded prices, the 15-only rival appears to save 15,850,599.2 modeled nanoseconds per detection with next-support disclosures. Revealing $y$ cuts its detections from five to four at identical work. It now costs 452,068,361 more per detection than the reference. These are modeled differences, conditional on this table.

**Panel B does not reproduce the example.** Only 84012 reaches 400, at index 16. Endpoints alone suffice at every nonnegative price.
