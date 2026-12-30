# Research queue and review gates

The local coordinator checks the public [tracker](https://github.com/htvarkali/curvature-research/issues/4). It follows the [prospective protocol](PROTOCOL.md), then records research decisions and progress in [issue 18](https://github.com/htvarkali/curvature-research/issues/18). It checks the current Git revision against the expected parent before publishing. Only main is published.

## What advances automatically

1. Claude and Codex check the design before development. Fit on 128 fresh starts and select on 64 others per setting. Record deterministic tree hashes and reproduce the choices in an isolated checkout.
2. Both roles review the policy lock before evaluation. The coordinator runs the pinned CPU and GPU commands on the same Mac. It checks the model and data digests before each stage. CPU collection resumes by 16-attempt shard. GPU measurement resumes at cell boundaries. The protocol specifies the only permitted cohorts. There is no remote compute fallback.
3. Verify all tables and collect the evidence independently of the paper text. Both roles must support release of the same generated evidence. A changed base, unexpected paths, changed inputs, invalid tables or missing approvals block publication.
4. Write the follow-up one section at a time with alternating authors and reviewers. Each publication needs the writer's explicit approval and a matching second review. Keep all adverse findings. The original manuscript cannot be silently rewritten to include the extension.
5. Two critical reviews must agree on the evidence behind the [internal readiness criteria](PLAN.md). Reviewers must check novelty, statistics, generalization, reproducibility, measured costs and limitations. A positive recommendation is an internal assessment only. No submission, contact or fee is authorized.

## Further work

When the evidence is insufficient, address the most serious tractable objection first and review the correction. Use a fresh, independently reviewed replication only if it resolves a stated uncertainty. No repeated draws to obtain favorable significance. A new experiment outside the approved runner requires new review and trusted implementation. Report scientific or resource blockers and preserve unresolved questions. Do not manufacture a pass. No algorithm can guarantee acceptance at a conference.

If the host is asleep, the desktop app is closed, a subscription has no ordinary allowance, or the network or a required device is missing, the next job can be delayed. Idle checks do not imply research progress. Apply the stage: paused label to issue 4 to block new publication. The active switch on the local Claude Desktop task stops future checks.
