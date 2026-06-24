# A100 PCIe Hotset Experiments

This document defines the next A100 PCIe hotset experiments for this branch.
The branch remains diagnostic-first: do not add real preload behavior until the
expected effect is measured and the preload size is deliberately bounded.

## Why Session-Local Hotsets

The A100 PCIe measurements show that selected expert cold misses are expensive.
Each expert miss streams multiple tensors from host/storage into GPU memory, and
the cost is visible as staged reads, H2D uploads, and synchronization waits.

Recent multi-turn diagnostics show session-level locality. A hotset exported
from previous related turns can predict a meaningful share of later selected
experts. This makes a resident hotset worth testing, but only after measuring
which profile size gives useful miss reduction without excessive startup cost or
resident-cache disruption.

## First Real Preload Experiment

The first real preload experiment should start with a small fixed cap:

```text
DS4_CUDA_HOTSET_PRELOAD=/path/profile.csv
DS4_CUDA_HOTSET_PRELOAD_LIMIT=500
```

Top500 is intentionally conservative:

- it bounds startup work and makes failures easy to diagnose;
- it should fit comfortably inside the existing resident expert-cache budget;
- it exercises the preload path without trying to solve the whole workload;
- it reduces the chance of interfering with normal resident-cache behavior;
- it gives a clean comparison against the existing top500 coverage diagnostics.

The purpose of the first preload run is not maximum speed. The purpose is to
prove that preloading selected experts from a profile can reduce first-use
misses, staged-read traffic, and H2D traffic without changing correctness.

## Why Full Profile Preload Is Deferred

The cumulative Turn 1+2 profile in the first multi-turn diagnostic contained
4780 unique `(layer, expert)` pairs. That profile predicted 93.72% of Turn 3
decode selections, but preloading it as a first experiment is too aggressive.

Full-profile preload is deferred because:

- it would consume about the same scale of memory as the full useful resident
  cache budget;
- startup cost may dominate short generations;
- loading thousands of experts at startup makes it harder to isolate bugs;
- it may perturb eviction/reuse behavior in ways that are hard to debug;
- the first experiment should validate mechanics before chasing high coverage.

Raising the preload cap should require evidence, not intuition.

## Evidence Needed To Raise The Limit

Increase the preload limit only if the previous limit shows:

- strong cross-turn coverage on related prompts;
- meaningful first-use miss reduction;
- meaningful staged-read and H2D traffic reduction;
- acceptable startup cost;
- no increase in reload misses;
- no unexpected cache evictions;
- no negative effect on resident cache behavior;
- no output correctness regression.

Useful candidate limits after top500 are:

```text
1000
2000
4000
full profile
```

Each increase should be measured independently.

## Required Metrics

Every preload or preload-simulation experiment must report:

- profile size;
- estimated GiB;
- coverage;
- avoided first-use misses;
- remaining misses;
- staged-read bytes avoided;
- generation tokens/s;
- cache evictions;
- reload misses.

For real preload experiments, also report:

- preload time;
- preload staged-read bytes;
- preload H2D bytes;
- resident expert-cache occupancy before decode;
- resident expert-cache occupancy after decode.

## Suggested Baseline Commands

Start with simulation:

```sh
DS4_CUDA_STREAM_TIMING=1 \
DS4_CUDA_HOTSET_SIMULATE_PRELOAD=/tmp/ds4-hotset-profile.csv \
./ds4 --cuda --nothink --ssd-streaming \
  --ssd-streaming-cache-experts 32GB \
  --ctx 2048 --temp 0 -n 128 \
  -p "Prompt related to the exported profile."
```

Then test real preload only after the preload path exists:

```sh
DS4_CUDA_STREAM_TIMING=1 \
DS4_CUDA_HOTSET_PRELOAD=/tmp/ds4-hotset-profile.csv \
DS4_CUDA_HOTSET_PRELOAD_LIMIT=500 \
./ds4 --cuda --nothink --ssd-streaming \
  --ssd-streaming-cache-experts 32GB \
  --ctx 2048 --temp 0 -n 128 \
  -p "Prompt related to the exported profile."
```

## Notes Potentially Useful Upstream

The A100 PCIe work may be useful to upstream DS4 even if the hotset branch
remains experimental:

- on this A100 PCIe system, the main bottleneck is selected expert cold miss
  traffic, not `cudaDeviceSynchronize`;
- the streaming branch showed that batching gate/up/down uploads reduced upload
  synchronization calls by about 3x;
- a session-local hotset from previous turns predicted about 55% of first-use
  misses in a later related short run;
- top2000 coverage is good, but the ranking is not fully stable between turns;
- cumulative session hotsets predict later selections better than a single-turn
  top2000 profile.

These findings point toward explicit PCIe-aware residency controls rather than
more fine-grained streaming as the only strategy for large discrete GPUs.
