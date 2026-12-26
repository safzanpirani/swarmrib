# How often can agents reuse a tool result?

**Do not build the exchange.** The threshold was 10% of tool wall time or new input
in multi-agent work. Even with advance knowledge of matching results, the estimated
saving was 0.13% of active tool wall time. Returning the same bytes removes no input
by itself. The matching text accounted for about 0.84% of new input.

## Fourteen days ending 2026-12-26 at 12:50 UTC+05:30

661 sessions made 99,031 paired calls. They took an estimated 811,581 tool-seconds
and returned about 67,119,176 text tokens. Each percentage uses its column total.

| Earlier request | Repeats (%) | Tool seconds (%) | Result tokens (%) | Same result | Different |
|---|---:|---:|---:|---:|---:|
| Same session | 8,477 (8.56) | 435,035 (53.60) | 2,337,844 (3.48) | 1,164 | 7,313 |
| Other session, 1 min | 2,511 (2.54) | 226,681 (27.93) | 1,434,785 (2.14) | 299 | 2,212 |
| Other session, 10 min | 4,563 (4.61) | 376,643 (46.41) | 2,909,728 (4.34) | 747 | 3,816 |
| Other session, 60 min | 6,255 (6.32) | 409,979 (50.52) | 4,633,254 (6.90) | 1,400 | 4,855 |
| Same or other within 60 min | 10,249 (10.35) | 450,796 (55.55) | 5,318,299 (7.92) | 2,416 | 7,833 |

Same-session history spans the window. Other-session windows compare starts and nest.
Each row compares the latest qualifying request. The last row counts each repeat once.

Waits explain 446,261 of the 450,796 repeated seconds. An identical wait request
can concern a different job. Removing waits, human prompts and recognized shell waits
leaves 93,183 calls, 301,201 tool-seconds and 64,782,104 estimated text tokens.

| Earlier request | Repeats (%) | Tool seconds (%) | Result tokens (%) | Same | Different |
|---|---:|---:|---:|---:|---:|
| Same session | 4,630 (4.97) | 4,134.7 (1.37) | 656,798 (1.01) | 1,098 | 3,532 |
| Other session, 1 min | 374 (0.40) | 25.4 (0.008) | 513,928 (0.79) | 269 | 105 |
| Other session, 10 min | 1,229 (1.32) | 208.0 (0.07) | 1,441,200 (2.23) | 707 | 522 |
| Other session, 60 min | 2,580 (2.77) | 514.8 (0.17) | 3,004,308 (4.64) | 1,352 | 1,228 |
| Same or other within 60 min | 6,178 (6.63) | 4,535.2 (1.51) | 3,490,312 (5.39) | 2,357 | 3,821 |

## Where the work went

| Tool or operation | Calls | Median solo ms¹ | Repeats | Repeat seconds | Same | Same seconds |
|---|---:|---:|---:|---:|---:|---:|
| Local and skill reads | 28,572 | 9 | 5,672 | 511.5 | 2,295 | 107.0 |
| grep, glob, find | 1,513 | 12 | 0 | 0 | 0 | 0 |
| Tests | 998 | 2,719 | 33 | 557.8 | 0 | 0 |
| Builds | 176 | 7,495 | 5 | 154.5 | 1 | 60.0 |
| Type checks | 471 | 707 | 19 | 91.6 | 0 | 0 |
| Web requests | 3,556 | 1,353 | 8 | 236.4 | 2 | 0.6 |

¹ One call in the batch, no media. Selected categories only. Shell classification
uses recognizable invocation patterns. Wrappers and compound commands add uncertainty.
The one matching build returned a background notice. Neither web hit qualifies for reuse.

Of 7,833 disagreements, 4,063 involved waits or live state. In 2,668 the media
matched but the text differed. In 213 the media changed. A recorded write overlapped
62 pairs and file size or revision changed in 67 more. Errors explain 289 and
background notices 91. Removing time-like values reconciled 26. Sorting lines alone
reconciled 0. Shortening affected 186 more. The remaining 168 have no clear signal.
These are mutually exclusive indicators, not proof of the underlying cause.

## Decision on multi-agent work

498 child sessions shared 51 parents with at least one other active child. I compared
within each family. The 61,148 non-wait calls occupied 129,880 seconds of wall time.
The sessions reported 230,914,299 new input tokens, including cache writes, excluding hits.

| Hypothetical removal | Calls | Wall seconds (%) | Result text tokens (% of new input) |
|---|---:|---:|---:|
| Any earlier equal sibling result within 60 min | 957 | 9.9 (0.008) | 1,843,001 (0.80) |
| Also allow any earlier equal result in the same session | 2,052 | 164.2 (0.13) | 1,939,921 (0.84) |
| Of those, completed file reads with no sign of change² | 1,316 | 80.7 (0.06) | 225,662 (0.10) |
| All repeats, even wrong answers | 5,274 | 2,193.6 (1.69) | 2,528,898 (1.10) |

² Same resolved file, identical content blocks, no recorded write, error, skew,
shortening or background return. Media account for 1,114 of these reads. Text-only
reads account for 0.8 wall seconds. The logs lack complete input hashes, missing-file
reads and environment snapshots. **Zero seconds and zero tokens are provably saved.**
The estimates above assume free validation and instant hits, even for 13 equal calls
still in flight. Removing the time limit on siblings raises 164.2 seconds to 168.4.

The token column assumes the model could skip the result. A replay still sends it.
The 2,052 matches preceded 943 model turns. Charging their entire fresh inputs to
those hits gives 13.21%, including old prefixes, other results and instructions.
Charging only positive prompt growth up to fresh input gives 5.93% even if shrinking,
flat or incomparable prompts pay their full fresh input. This includes media but
cannot isolate image tokens or predict extra prefix hits. Neither is a measured saving.

## Incremental replay

Of 57 repeated test, build or check requests, 23 pairs finished successfully in
sequence. Only 2 test pairs had no logged edit under the working folder. Both used
remote or network tooling and returned different results. Skipping both would remove
58.2 wall seconds (0.045% of multi-agent wall) at most under that proxy. Even skipping
all 23 removes only 89.8 seconds. Unlogged writes and unrelated edits bias the proxy
in opposite directions. No pair established an unchanged dependency set.

## Counting and confidence

- I streamed 1,080 session files and 466 change logs. Message ID plus timestamp
  removed 281 copied calls and distinguished 4 ID collisions. I paired by call ID,
  excluded 5 orphan results and retained retries. 354 repeats followed failures.
- Keys include tool, session and effective working folders, and sorted argument keys
  without null options. Strings and arrays stay exact. Ties follow message and call order.
- Equality compares hashes of ordered content blocks and error status. Counts are
  reliable for recorded output only. Of 2,416 matches, 140 showed shortening. Two
  had different stored originals. The file estimate excludes flagged spills and cuts.
- Tool time sums 49,891 native timings and estimates the rest from assistant completion
  or the previous finish in the batch. 66 reversed clocks count as zero. Detached work
  stops at handoff. Hidden waits remain possible. Wall time unions intervals per family
  before and after removal. It estimates occupied time, not end-to-end latency.
  Charging full dispatch latency instead gives 0.67% for equal hits and 2.35% for all repeats.
- 53,654 results had usable token estimates. I applied their pooled tokens per character
  by category and media presence to the rest. Text shares are approximate. The logs
  omit image token counts. Character shares for the first four rows were 3.15%, 2.01%,
  4.20% and 6.88%.

Direction 6, paired controls, has the strongest case. Measure fresh input with and
without sharing on the same workload before attributing prefix hits to repeated tools.
