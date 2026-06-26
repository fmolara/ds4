# A100 PCIe Agent/Server Policy

This document records the current policy direction for persistent chat,
server, and coding-agent workloads on the A100 80GB PCIe reference system.

The branch is still experimental. The goal is to reduce perceived latency and
improve steady interactive throughput without making DS4 harder to merge with
main/upstream.

## Policy Summary

For persistent agent/server use, the most useful proven behavior is preserving
the CUDA resident expert cache across turns.

The current experimental policy is:

1. Preserve the resident expert cache between turns.
2. Do not block the first answer on hotset preload.
3. Load any profile-derived hotset opportunistically only after the session has
   started and the GPU is otherwise idle.
4. Treat preload as a bounded background activity, not as mandatory startup
   work.
5. Keep streaming available as the cold fallback for experts that are not
   resident.

## Resident Cache Preservation

`DS4_CUDA_PRESERVE_RESIDENT_CACHE_DURING_PREFILL=1` should be considered the
default experimental server policy for this branch.

The measured persistent-session result was clear:

- baseline wall time: about 157.49 s;
- preserve resident cache wall time: about 119.67 s;
- preserve plus preload top2000, excluding preload: about 117.72 s;
- preserve plus preload top2000, including preload: about 125.09 s.

Preserving the cache directly helps multi-turn workloads because experts loaded
during one turn remain available to later turns. This matches the intended
server/agent use case better than repeatedly clearing resident state at prefill
boundaries.

## Startup Preload Policy

Blocking startup preload should not become the default.

The preload diagnostics show that preloaded experts are genuinely useful:

- top500: 471 of 500 entries were used before eviction;
- top1000: 890 of 1000 entries were used before eviction.

However, blocking preload mostly moves I/O earlier in the request lifecycle.
In a 10-turn coding-agent style session, startup preload reduced decode misses
and decode staged-read traffic, but did not materially improve perceived
latency or total wall time:

| Mode | Avg generation | Avg first token | Wall | Wall excluding preload | Decode misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preserve only | 3.54 t/s | 18.48 s | 255.26 s | 255.26 s | 7903 |
| Preserve + top500 preload | 3.57 t/s | 18.55 s | 254.72 s | 253.02 s | 7443 |
| Preserve + top1000 preload | 3.54 t/s | 18.95 s | 257.19 s | 253.70 s | 7107 |

Top1000 saved more decode I/O than top500, but it also increased blocking
startup work. That is the wrong tradeoff for an interactive coding-agent
server, where the first answer should not wait for speculative preload.

## Future Async Preload

Future preload should be asynchronous and opportunistic.

The first design target is:

1. Answer Turn 1 without waiting for large hotset preload.
2. After Turn 1, build or import a session hotset profile.
3. While the GPU is idle, preload the most likely resident experts.
4. Stop immediately when user work arrives.
5. Resume only if the session remains active and the resident cache has room.

The intended lifecycle is:

```text
Turn 1 decode
  -> build a bounded preload queue from session/profile observations
  -> wait until the GPU is otherwise idle
  -> run one small preload tranche
  -> cancel immediately if a new prompt arrives
  -> repeat only while the session remains active and useful
```

The preload scheduler infrastructure should therefore be able to represent
queued work without executing it, cancel that work cheaply, and report whether
queued entries were eventually useful. Queueing policy and execution policy
must remain separate so that a future server can discard stale speculative work
as soon as user-visible work appears.

The initial preload ladder should be:

```text
top100 -> top500 -> top1000
```

Each step should be attempted only if:

- the process is idle;
- previous preloaded entries were actually used;
- resident cache occupancy and eviction pressure are acceptable;
- preload I/O does not delay user-visible generation;
- the session appears likely to continue.

`top2000` and the full observed profile, currently about `top4780` in the
measured cumulative session, are deferred. They have good coverage, but they
are too large for a first background policy and may pollute or churn the
resident cache in short sessions.

## Priority Rules

The first async policy should prefer simple ranking over complex scheduling:

- load the most frequently selected `(layer, expert)` pairs first;
- skip rows already resident;
- stop at the current ladder limit;
- do not rebalance layers unless measurements show layer starvation;
- do not evict useful session-discovered experts just to satisfy preload.

Frequency-first is the right initial rule because the exported hotset profile
already ranks rows by selected slots. Per-layer balancing may become useful if
the profile over-concentrates on a few layers and produces early evictions in
others, but that should be measured before adding policy complexity.

The initial queue builder keeps scoring and ordering separate. It scores each
candidate from observed session frequency, first-use misses, recency, imported
profile evidence, and a reserved preload penalty. It then builds the final
queue with a balanced round-robin over layers: each layer contributes at most
one candidate per pass, using its local priority order. This prevents one
high-frequency layer from monopolizing the front of the future async preload
queue before we have measurements proving that such concentration is useful.

## Why a100-pcie-streaming May Still Win Today

The `a100-pcie-streaming` branch may still win some short benchmarks today even
though it is less aligned with the A100 PCIe philosophy.

That branch accumulated targeted improvements in the existing streaming-first
runtime:

- larger CUDA SSD streaming expert-cache budgets;
- better cache diagnostics;
- prefill/global-cache experiments;
- fixes for destructive cache reallocation;
- batched gate/up/down upload experiments.

Those changes reduce the cost of the current path without requiring a new
server-oriented residency policy. As a result, `a100-pcie-streaming` can look
better on one-shot or short scripted tests.

The hotset branch is intentionally stricter. It starts from main, preserves DS4
naming and layout, and asks a different question: how should a persistent
server use A100 PCIe memory so that user-visible turns avoid fine-grained
host-to-GPU traffic? That design may require async scheduling and better
resident-cache policy before it beats the more mature streaming branch in raw
tokens/s.

## Metrics Required Before Async Preload

Do not implement or enable async preload policy without measuring at least:

- first-token latency per turn;
- generation tokens/s per turn;
- total session wall time;
- wall time excluding preload;
- preload wall time;
- preload staged-read bytes and time;
- preload H2D bytes and sync/wait time;
- decode staged-read bytes and time;
- decode H2D bytes and sync/wait time;
- selected expert cache hits, misses, and evictions;
- first-use misses;
- seen-before misses;
- resident cache releases and released entries;
- resident cache occupancy before and after preload;
- preload-origin loaded entries;
- preload-origin entries used before eviction;
- preload-origin entries evicted before first hit;
- preload-origin entries still resident at session end;
- preload-origin decode hits;
- session-miss-origin loaded, hit, and evicted entries.

The key acceptance test is not higher one-shot benchmark throughput. The key
acceptance test is lower user-perceived latency over persistent coding-agent
sessions without increasing eviction churn or blocking the first answer.

## Next Implementation Step

The next implementation should not be a full background scheduler.

The next step should be a small, gated async-preload prototype that:

- runs only when explicitly enabled;
- starts only after Turn 1;
- loads at most top100 first;
- records whether loaded entries are later used;
- stops on any user-visible work;
- never changes correctness or MoE kernel behavior;
- never changes default runtime behavior.

Only after top100 shows useful idle-time behavior should the ladder advance to
top500, then top1000.
