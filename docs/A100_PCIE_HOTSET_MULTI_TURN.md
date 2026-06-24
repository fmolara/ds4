# A100 PCIe Hotset Multi-Turn Diagnostic

This note records a short diagnostic run on the `a100-pcie-hotset` branch.
The goal was to measure whether routed MoE expert selections show enough
session locality to justify a future residency-first hotset policy.

No expert preload was enabled. The runs used diagnostic export/compare only:

- `DS4_CUDA_STREAM_TIMING=1`
- `DS4_CUDA_HOTSET_EXPORT=/tmp/ds4-hotset-turnN.csv`
- `DS4_CUDA_HOTSET_COMPARE=/tmp/profile.csv`

## Setup

Hardware and backend:

- NVIDIA A100 80GB PCIe
- CUDA backend
- SSD streaming enabled
- explicit streaming expert cache: `--ssd-streaming-cache-experts 32GB`
- context: `--ctx 2048`
- deterministic generation: `--temp 0`
- short generations: `-n 64`

The three turns were run as separate CLI invocations. This is not a live
interactive process with persistent GPU state. The only state carried between
turns was the exported hotset CSV profile.

Prompts were related:

1. Turn 1: a programmer rediscovers C.
2. Turn 2: the story continues with UNIX.
3. Turn 3: the story continues with Plan 9.

## Exported Profiles

| Profile | Unique `(layer, expert)` pairs |
|---|---:|
| Turn 1 | 3606 |
| Turn 2 | 3496 |
| Turn 3 | 3470 |
| Cumulative Turn 1+2 | 4780 |

The cumulative Turn 1+2 profile was built by summing rows with the same
`(layer, expert)` key and sorting again by descending selected slots.

## Per-Turn Decode Stats

| Turn | Generation t/s | Decode selections | Unique pairs | Hits | Misses | Miss rate |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.73 | 16254 | 3606 | 12648 | 3606 | 22.19% |
| 2 | 2.80 | 16254 | 3496 | 12758 | 3496 | 21.51% |
| 3 | 2.84 | 16254 | 3470 | 12784 | 3470 | 21.35% |

The miss rate remains around 21-22% in these short, cold-process runs. Since
there were no evictions in the measured profiles, most misses are first-use
misses for experts that were not yet resident in the per-run cache.

## Cross-Turn Coverage

Coverage is computed over selected slots in the current turn. A selected slot
is covered if its `(layer, expert)` pair exists in the comparison profile.

| Comparison | Profile size | Covered selections | Uncovered selections | Coverage |
|---|---:|---:|---:|---:|
| Turn 2 vs Turn 1 full | 3606 | 13378 | 2876 | 82.31% |
| Turn 2 vs Turn 1 top2000 | 2000 | 11200 | 5054 | 68.91% |
| Turn 3 vs Turn 2 full | 3496 | 14199 | 2055 | 87.36% |
| Turn 3 vs Turn 2 top2000 | 2000 | 12402 | 3852 | 76.30% |
| Turn 3 vs cumulative Turn 1+2 full | 4780 | 15234 | 1020 | 93.72% |
| Turn 3 vs cumulative Turn 1+2 top2000 | 2000 | 12723 | 3531 | 78.28% |

The full previous-turn profile already covers a large share of the next turn.
The cumulative Turn 1+2 profile covers 93.72% of Turn 3 selections, which is a
strong signal that session-level locality exists.

The top2000 subset is less complete. It covers 68.91% to 78.28% of selections
in these runs. This suggests that a fixed top2000 hotset is useful but not
sufficient by itself if the target is 90-95% decode selection coverage.

## Top2000 Stability

| Sets | Overlap | Overlap % | Jaccard |
|---|---:|---:|---:|
| Turn 1 top2000 vs Turn 2 top2000 | 1170 / 2000 | 58.50% | 41.34% |
| Turn 2 top2000 vs Turn 3 top2000 | 1295 / 2000 | 64.75% | 47.87% |
| Cumulative Turn 1+2 top2000 vs Turn 3 top2000 | 1303 / 2000 | 65.15% | 48.31% |

The hotset is not static at the top2000 boundary. There is meaningful overlap,
but the ranking changes enough that a purely fixed top2000 preload would miss a
substantial fraction of next-turn selections.

## Interpretation

The measurements support the hotset branch premise:

- there is clear cross-turn locality;
- cumulative session profiles are much stronger than single-turn top-N subsets;
- a full cumulative profile from two related turns covered 93.72% of the next
  turn's decode selections;
- a top2000-only profile covered only 78.28% of that same next turn.

For A100 PCIe, this points toward an adaptive residency policy rather than a
small static hotlist. The next useful diagnostic question is how much HBM would
be needed for cumulative profiles at different coverage targets, for example
90%, 95%, and 99%, and whether per-layer caps can preserve most of the coverage
with a smaller resident set.

## Constraints And Caveats

- These are short runs (`-n 64`), so they primarily measure early decode
  behavior.
- Each turn was a separate process. The GPU cache was not actually preserved.
- The comparison profile only measures potential coverage. It does not prove
  throughput improvement until resident preload is implemented.
- The workload used related prompts, so unrelated prompts may show lower
  cross-turn locality.
- No runtime behavior was changed by these diagnostics.

## Current Conclusion

A future hotset preload experiment is justified, but it should not start with a
small hard-coded top2000. A better first experiment would use a cumulative
session profile with a configurable size or memory budget, then report actual
decode miss reduction and H2D traffic reduction against the measured potential
coverage.
