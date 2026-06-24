# A100 PCIe Streaming Experiment

This branch records an attempt to improve DS4 CUDA SSD streaming on a discrete
NVIDIA A100 80GB PCIe system while preserving the original DS4 design
philosophy: make a very large MoE model runnable by streaming weights and
caching only the most useful expert subset.

The experiment used DeepSeek V4 Flash q2-imatrix with `ds4flash.gguf`, CUDA
12.4, and `sm_80`.

## What Was Changed

The branch stayed deliberately conservative. It added diagnostics first, then
small gated experiments:

- compact CUDA SSD streaming timing counters;
- phase-split prefill/decode streaming counters;
- decode hit-origin tracking for resident expert-cache hits;
- per-window decode timing and throughput reports;
- CUDA event timing buckets for broad decode execution attribution;
- automatic CUDA SSD streaming expert-cache budget selection for large GPUs;
- experimental prefill seeding of the resident expert cache;
- protection against destructive growth reallocation of a non-empty resident
  expert cache;
- gated batching of gate/up/down uploads for a resident expert-cache miss;
- end-command synchronization classification and a gated narrow sync experiment.

Most behavior-changing experiments are behind environment variables. The branch
is useful as a measurement record, not as a clean upstreamable performance
series.

## Result

The original CUDA behavior on this server was poor:

- normal CUDA decode was around 1.6-1.7 tokens/s;
- automatic CUDA SSD streaming was around 1.8 tokens/s;
- explicit 32 GiB resident expert cache improved decode to roughly 4 tokens/s.

The most useful streaming improvements were:

- choosing a 32 GiB automatic expert-cache budget on large CUDA GPUs;
- letting prefill populate the resident expert cache;
- preserving a non-empty resident cache when a later live-memory check would
  otherwise grow and destructively reallocate it;
- reducing per-miss upload waits by batching gate/up/down uploads.

With a 48-64 GiB expert cache and prefill global cache enabled, short runs
reached roughly 5 tokens/s overall, and longer stable decode windows reached
about 6.1-6.6 tokens/s. Instrumentation changes the exact numbers, but the
important conclusion is stable: the branch did not approach 10 tokens/s on this
A100 PCIe server.

## Why This Path Stops Here

The remaining bottleneck is architectural rather than a small cache-policy bug.
DS4's streaming design makes sense when the host and GPU behave close to a
shared-memory system. On an A100 PCIe server they do not.

A resident expert-cache miss is expensive:

- selected experts must be discovered;
- cache misses trigger host/file reads;
- gate, up, and down expert tensors must cross PCIe;
- CUDA synchronization points frequently make those costs visible in the token
  latency path;
- even after batching individual expert uploads, the miss still remains a
  high-latency PCIe event.

Increasing the cache helps until the hot expert set is mostly resident, but the
plateau arrives well below the desired throughput. Once miss traffic is reduced,
the remaining time is dominated by small decode steps, synchronization,
selected-cache preparation, and DSV4 MoE execution overhead. Continuing to tune
the same reactive streaming architecture is unlikely to produce a large jump.

For this hardware class, the better direction is a different design principle:
prefer data residency and explicit hot-set placement over aggressive streaming.
That is outside the scope of this branch and should start from `main`, not from
the accumulated diagnostic experiment.

## Status

This branch should be considered frozen as an A100 PCIe streaming experiment.
It documents a useful negative result:

- DS4 CUDA SSD streaming can be improved substantially on A100 PCIe;
- the best observed path here reaches roughly 6 tokens/s in stable windows;
- the original streaming philosophy is not enough for this hardware profile;
- future A100 PCIe work should focus on resident/hot-set execution, not on more
  incremental miss-path tuning.
