# A100 PCIe Hotset Lessons Learned

This is an engineering laboratory notebook for the `a100-pcie-hotset`
branch. It is not user documentation, not a README, and not a design
specification. Its purpose is to preserve experimental memory: what was tried,
why it was tried, what was measured, what worked, what failed, and what remains
unknown.

Negative results are part of the record. An experiment that prevents future
developers from repeating an unproductive direction is a successful experiment.

## 1. Original Hypothesis

The branch was created after the `a100-pcie-streaming` work showed that the
current CUDA SSD streaming path can be improved, but remains fundamentally
shaped by fine-grained host-to-GPU movement.

The A100 80GB PCIe system is not a unified-memory machine. It has large HBM,
large host RAM, and a PCIe boundary between them. Any runtime strategy that
assumes model bytes can be treated like cheap GPU-local memory is likely to
lose throughput during decode, especially with MoE experts selected at token
time.

The `a100-pcie-streaming` branch tried to improve the existing DS4 philosophy:
keep the model large, stream aggressively, reduce obvious overheads, and keep
the current architecture recognizable. That branch accumulated useful fixes and
diagnostics, and in some short benchmarks it can still win.

The `a100-pcie-hotset` branch asks a different question:

- What if the primary objective is persistent server/agent latency rather than
  maximum model size?
- What if A100 PCIe should prefer residency and locality over fine-grained
  streaming?
- Can session history predict a useful resident expert working set?
- Can DS4 remain merge-friendly with upstream while testing these ideas?

Initial assumptions:

- Decode is more important than prefill for interactive server use.
- Expert misses are more expensive than raw GPU compute suggests, because each
  miss becomes staged read, H2D upload, synchronization, and cache churn.
- A persistent process should exploit temporal locality across turns.
- Startup latency matters. Blocking the first answer on speculative preload is
  probably the wrong tradeoff.
- The branch should preserve DS4 naming and layout to reduce merge friction.

## 2. Major Discoveries

### cudaDeviceSynchronize Was Not The Main Bottleneck

Nsight showed many `cudaDeviceSynchronize` and `cudaStreamSynchronize` calls,
so synchronization looked like an obvious target. Instrumentation later showed
that narrowing synchronization alone was not the dominant opportunity in the
hotset workload.

The most important decode costs remained selected expert miss traffic:
staged reads, H2D uploads, and waiting for the data needed by routed MoE.

Lesson: API call counts can be misleading. A high synchronization count is not
automatically the limiting factor if the synchronization is waiting on real
data movement.

### Batching Gate/Up/Down Uploads Helped In The Streaming Branch

In the `a100-pcie-streaming` line of work, batching the three tensors for one
missed expert reduced upload synchronizations from three per expert miss to one
per expert miss. That produced measurable improvement and confirmed that
fine-grained miss handling has avoidable overhead.

This is not a complete solution for A100 PCIe. It reduces per-miss overhead,
but it does not remove the underlying problem: decode still depends on many
small expert misses crossing PCIe.

Lesson: reduce per-miss overhead, but do not confuse that with eliminating
miss cost.

### Staged Reads Dominate Decode Miss Cost

Phase-split timing showed that decode miss handling spends substantial time in
staged reads and associated upload/wait paths. H2D sync is visible, but the
larger pattern is selected expert cold-miss traffic.

Representative persistent-session preserve-only result:

- decode misses: about 7900-8100 in a 10-turn coding-agent session;
- staged reads: about 52-53 GiB;
- staged read time: about 24-26 s;
- H2D bytes: about 52-53 GiB.

Lesson: any serious A100 PCIe strategy must reduce decode misses or make them
occur outside user-visible time.

### Resident Cache Preservation Is The Main Proven Win

`DS4_CUDA_PRESERVE_RESIDENT_CACHE_DURING_PREFILL=1` prevents prefill from
clearing the resident expert cache when prefill uses selected-load with
`allow_global_cache=0`.

This was a major improvement for persistent interactive use:

- baseline persistent wall time: about 157.49 s;
- preserve resident cache wall time: about 119.67 s;
- preserve plus preload top2000 excluding preload: about 117.72 s;
- preserve plus preload top2000 including preload: about 125.09 s.

The preservation experiment changed a memory policy, not math. It did not make
prefill use the resident cache. It simply avoided destroying useful resident
decode state across turns unless fallback was needed.

Lesson: for persistent chat/server processes, preserving useful resident state
across turns is more important than speculative preload.

### Session Locality Exists

Hotset export, import, compare, and simulation showed that a previous or
cumulative session profile predicts later related turns better than a single
isolated prompt.

Observed pattern:

- related prompts select overlapping `(layer, expert)` pairs;
- cumulative session hotsets predict later turns better than one-turn hotsets;
- top2000 coverage is good, but ranking is not perfectly stable;
- session history is real signal, not noise.

Lesson: future preload should use session-local evidence, but it must respect
resident cache pressure and user-visible latency.

### The Queue Head Converges

The diagnostic preload queue builder showed that the front of the queue
stabilizes faster than the full queue.

In a 10-turn coding-agent session:

- final candidates: 6723;
- final estimated queue size: about 44.32 GiB;
- top100 size: about 0.66 GiB;
- top500 size: about 3.30 GiB;
- top1000 size: about 6.59 GiB;
- top100 overlap after warmup: about 89-97%;
- top500 overlap after warmup: about 83-93%;
- top1000 overlap after warmup: about 77-87%.

Full queue growth continued after Turn 3. The head converged; the full set did
not.

Lesson: a future async scheduler should consume bounded prefixes, not treat the
whole observed queue as a preload target.

### Startup Preload Is Not A Good Default Policy

Startup preload can reduce decode misses, but it blocks the first answer and
does not clearly improve perceived latency in short interactive sessions.

Measured 10-turn coding-agent style session:

| Mode | Avg generation | Avg first token | Wall | Wall excluding preload | Decode misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Preserve only | 3.54 t/s | 18.48 s | 255.26 s | 255.26 s | 7903 |
| Preserve + top500 preload | 3.57 t/s | 18.55 s | 254.72 s | 253.02 s | 7443 |
| Preserve + top1000 preload | 3.54 t/s | 18.95 s | 257.19 s | 253.70 s | 7107 |

Top1000 saved decode I/O but did not improve the user-perceived session enough
to justify blocking startup.

Lesson: preload must be opportunistic, cancellable, and outside the critical
path.

## 3. Negative Results

### Startup Preload Top2000

Startup preload top2000 reduced decode I/O, but its blocking cost made total
short-session wall time worse than preserve-only:

- preserve-only wall: about 119.67 s in the earlier 3-turn persistent test;
- preserve plus top2000 excluding preload: about 117.72 s;
- preserve plus top2000 including preload: about 125.09 s;
- preload time: about 7.374 s;
- evictions: about 2977.

Why it failed:

- it moved work before the first answer;
- it occupied cache slots before the session had fully revealed its working
  set;
- it caused eviction churn;
- short sessions did not amortize the blocking preload cost.

Conclusion: top2000 may be useful only as background work, not as blocking
startup behavior.

### Queue-Head Manual Preload

The first manual preload experiment consumed the head of the just-built queue
after the same turn. It loaded almost nothing:

- top100: loaded 0, skipped resident 1000;
- top500: loaded 1, skipped resident 4999.

Why it failed:

- the queue head describes what was hot in the turn that just ran;
- those entries were already loaded by decode misses;
- resident cache preservation kept them resident;
- immediate post-turn preload of the head was redundant.

Conclusion: the queue head is a diagnostic and ranking signal, not immediate
post-turn work.

### Scan1000/Load50

The scan-deeper manual experiment scanned up to 1000 queue entries and loaded
up to 50 missing entries after each turn. It was nearly a no-op:

- calls: 10;
- scanned: 10000;
- loaded: 2;
- skipped resident: 9998;
- preload-origin decode hits: 42.

Why it failed:

- the first 1000 queue entries were still mostly resident;
- it did not reach far enough into missing-but-useful candidates;
- the effect was too small to matter.

Conclusion: shallow scan-deeper policy is mostly redundant with resident cache
preservation.

### Scan2000/Load100

Scan2000/load100 found some useful entries:

- loaded: 75;
- used entries: 55;
- preload-origin decode hits: 434;
- evicted unused: 20;
- evicted used: 15.

But it did not improve wall time or decode I/O convincingly:

- preserve-only wall: about 260.02 s;
- scan2000/load100 wall: about 259.48 s;
- decode misses stayed around 8060-8080;
- staged read stayed around 53 GiB.

Why it failed:

- useful preloaded entries were not enough to shift aggregate decode cost;
- some entries were evicted before or after use;
- synchronous work after each turn remained on the session path.

Conclusion: deeper scanning can find useful experts, but usefulness alone is
not enough. It must reduce user-visible miss traffic without causing churn.

### Scan4000/Load100

Scan4000/load100 was actively harmful:

- loaded: 574;
- used entries: 304;
- preload-origin decode hits: 1508;
- evicted unused: 96;
- evicted used: 64;
- decode misses increased to about 8536;
- staged read increased to about 56.37 GiB;
- wall time increased to about 264.11 s.

Why it failed:

- it reached far enough to load many missing entries, but also displaced
  useful resident session entries;
- cache pollution outweighed later preload hits;
- it increased total miss traffic instead of reducing it.

Conclusion: more preload is not necessarily better. Preload needs
eviction-aware filtering.

### False Assumptions

Assumption: if a previous-turn hotset predicts later turns, loading more of it
will help.

Reality: prediction is only useful if the entries can be loaded without
blocking the user or evicting more valuable residents.

Assumption: the hottest queue entries are the best preload targets.

Reality: immediately after a turn, the hottest entries are usually already
resident.

Assumption: reducing misses in isolation is enough.

Reality: wall time, first-token latency, staged-read time, H2D wait, and
eviction churn all matter. A policy can create useful preload-origin hits and
still lose.

## 4. Validated Principles

### Preserve Resident Cache Across Turns

Resident cache preservation is the strongest validated improvement on this
branch. Persistent server workloads should avoid clearing useful resident
expert state at prompt/prefill boundaries unless correctness, geometry, or
memory pressure requires it.

### Measure Before Optimizing

Several plausible optimizations were weak or harmful. The branch should keep
diagnostics ahead of policy changes. Useful metrics include:

- first-token latency;
- generation tokens/s per turn;
- staged-read bytes and time;
- H2D bytes and wait time;
- selected expert hits, misses, and evictions;
- resident cache releases;
- preload-origin hits and evictions;
- queue stability and overlap.

### Optimize For Persistent Server Workloads

Short one-shot benchmarks are not the target for this branch. The relevant
workload is a persistent process serving related turns, such as a coding-agent
backend.

The right metric is not maximum throughput after expensive setup. The right
metric is lower perceived latency across a real session.

### Session History Predicts Future Working Set

Session-local hotsets are useful signal. Cumulative history predicts related
future prompts better than a single-turn profile.

This supports future async preload, but only with careful scheduling and
eviction control.

### Startup Latency Matters More Than Benchmark Throughput

Blocking startup preload can make decode counters look better while making the
interactive experience worse. Preload work must not delay the first answer by
default.

### Queue Construction And Queue Execution Must Stay Separate

The diagnostic queue is valuable even when execution policies fail. Queue
construction should remain a measurement and ranking layer. Execution policy
should be separately gated, bounded, cancellable, and measurable.

## 5. Open Questions

### Asynchronous Preload

Can a future scheduler load small tranches only while the GPU is idle, stop
immediately when a new prompt arrives, and avoid user-visible latency?

Unknowns:

- where the clean idle boundary should live;
- whether a background thread is needed or whether explicit server-loop calls
  are enough;
- how to avoid interfering with CUDA streams used by decode.

### Eviction-Aware Preload

Manual preload failed when it displaced useful residents. A future policy needs
to estimate whether a candidate is worth evicting the current LRU entry.

Unknowns:

- what score should protect resident session-miss entries;
- whether preload-origin entries should be easier to evict than session-origin
  entries;
- whether cache age alone is insufficient.

### Adaptive Residency

The cache budget is fixed by policy today. A better runtime might adapt
resident capacity and preload tranche size based on observed miss cost,
evictions, and memory pressure.

Unknowns:

- how to detect harmful churn early;
- when to shrink or stop preloading;
- whether large resident caches hurt prefill or other buffers.

### Multi-Session Scheduling

A server may handle multiple users or agents. Session-local hotsets can conflict
with each other.

Unknowns:

- whether to keep per-session profiles;
- how to prevent one session from polluting another session's resident cache;
- whether the cache should be partitioned or global.

### Queue Aging

The queue currently accumulates evidence. Old session selections may become
less relevant after topic shifts.

Unknowns:

- how quickly queue entries should decay;
- whether recency should dominate frequency after prompt changes;
- how to detect a topic shift without expensive semantic machinery.

### Preload Usefulness Prediction

The runtime can count whether preloaded entries were later used, but it does
not yet predict usefulness before loading.

Unknowns:

- which features predict useful preload: frequency, recency, first-use misses,
  layer balance, profile source, or previous eviction history;
- whether top500 is usually a better bound than top1000;
- whether profile-derived entries should be treated differently from
  session-discovered misses.

## 6. Lessons For Future MoE Runtimes

These lessons are not specific to one model. They apply broadly to MoE runtimes
on discrete PCIe GPUs.

### PCIe Changes The Architecture

On unified-memory systems, aggressive streaming can be acceptable because the
CPU and GPU share memory fabric more directly. On discrete PCIe GPUs, every
missed expert can become a visible pipeline interruption.

Future MoE runtimes should treat host-to-GPU expert movement as a first-class
scheduling problem, not a hidden pointer access.

### Expert Residency Is A Policy Layer

MoE runtimes need explicit resident working-set policy:

- what is resident;
- why it is resident;
- when it was last used;
- where it came from;
- whether it was loaded by demand or preload;
- whether it has paid for itself.

Without this metadata, preload and eviction become guesswork.

### Demand Misses Are Expensive In Clusters

An expert miss is not just a read. It often includes multiple tensor reads,
H2D uploads, stream synchronization, cache metadata updates, and later compute
dependency. Gate/up/down tensors make this worse if handled independently.

Future runtimes should batch miss handling where possible and reduce the number
of synchronization points per expert.

### Preload Must Be Cancellable

Speculative preload is only useful if it does not delay user-visible work.
Background or opportunistic preload must stop immediately when decode/prefill
needs the GPU.

For agent workloads, perceived latency is more important than filling a cache
perfectly.

### Hotsets Are Real But Not Static

MoE expert selection has locality, especially across related turns, but the
working set keeps evolving. A runtime should exploit locality without assuming
the hotset is fixed.

This implies:

- bounded preload;
- aging;
- topic-shift sensitivity;
- feedback from actual preload hits and evictions.

### Useful Hits Are Not Enough

Scan4000/load100 produced many preload-origin hits and still lost overall.
The right metric is not "did preloaded experts get used?" The right metric is:

- did preload reduce demand misses?
- did it reduce staged reads and H2D waits?
- did it avoid evicting better residents?
- did it improve user-visible latency?

### Keep Diagnostics Permanent

The most valuable work on this branch has been observability:

- phase-split streaming counters;
- hotset coverage;
- import/export/compare/simulate;
- resident origin tracking;
- queue stability;
- negative-result documentation.

Future MoE runtimes should treat these diagnostics as part of the architecture,
not temporary debugging aids.
