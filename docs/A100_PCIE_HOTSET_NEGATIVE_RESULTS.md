# A100 PCIe Hotset Negative Results

This document records hotset preload experiments that did not justify a
runtime policy change on the A100 80GB PCIe reference system.

The goal is to keep the branch honest: a residency-first runtime should only
preload when measurements show lower user-visible latency or less harmful
decode I/O. Speculative preload that merely moves I/O around, pollutes the
resident cache, or adds synchronous work after a turn should not become policy.

## Manual Preload From The Just-Built Queue

The first manual preload experiment consumed the head of the diagnostic preload
queue immediately after the same decode turn that produced it.

This was ineffective because the queue head was already resident. With resident
cache preservation enabled, the hottest entries selected during a turn have
normally just been loaded by decode misses and are still in the resident cache
when the post-turn queue is built.

Measured 10-turn coding-agent session:

| Mode | Manual calls | Scanned/attempted | Loaded | Skipped resident | Failed | Result |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| top100 | 10 | 1000 | 0 | 1000 | 0 | no-op |
| top500 | 10 | 5000 | 1 | 4999 | 0 | effectively no-op |

Conclusion: do not synchronously consume the head of the queue after the same
turn. The queue head is useful as a description of the current resident hot
state, not as immediate preload work.

## Scan-Deeper Manual Preload

The second manual experiment scanned deeper into the queue, skipped resident
experts, and loaded only missing entries:

```text
DS4_CUDA_HOTSET_MANUAL_PRELOAD=1
DS4_CUDA_HOTSET_MANUAL_PRELOAD_SCAN=N
DS4_CUDA_HOTSET_MANUAL_PRELOAD_LOAD=N
```

This remained synchronous and post-turn. It had no background thread and no
idle detection.

Measured 10-turn coding-agent sessions:

| Mode | Wall | Wall excluding manual | Avg gen | Decode misses | Staged read | H2D sync | Manual loaded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| preserve only | 260.02 s | 260.02 s | 3.50 t/s | 8076 | 53.33 GiB / 25.519 s | 3.475 s | n/a |
| scan1000/load50 | 257.11 s | 257.07 s | 3.52 t/s | 8031 | 53.03 GiB / 24.497 s | 2.590 s | 2 |
| scan2000/load100 | 259.48 s | 259.11 s | 3.53 t/s | 8062 | 53.24 GiB / 25.382 s | 3.474 s | 75 |
| scan4000/load100 | 264.11 s | 261.78 s | 3.45 t/s | 8536 | 56.37 GiB / 27.167 s | 3.694 s | 574 |

Preload-origin usefulness:

| Mode | Loaded | Used entries | Decode hits | Evicted unused | Evicted used |
| --- | ---: | ---: | ---: | ---: | ---: |
| scan1000/load50 | 2 | 2 | 42 | 0 | 0 |
| scan2000/load100 | 75 | 55 | 434 | 20 | 15 |
| scan4000/load100 | 574 | 304 | 1508 | 96 | 64 |

Findings:

- `scan1000/load50` is nearly a no-op. It finds almost no missing experts in
  the scanned prefix.
- `scan2000/load100` finds useful missing entries, but it does not improve
  wall time or decode I/O in a convincing way.
- `scan4000/load100` is actively harmful in this session. It loads many
  experts, causes natural resident-cache evictions, increases decode misses,
  increases staged-read traffic, and lowers throughput.

## Policy Conclusion

Do not consume the just-built queue synchronously after the same turn.

The diagnostic queue is still useful as a ranking and observability structure,
but immediate post-turn consumption has the wrong shape:

- shallow consumption mostly skips already resident entries;
- deeper consumption starts to preload missing entries, but risks evicting
  session-useful residents;
- synchronous post-turn preload adds work to the user-visible session path;
- without idle detection, cancellation, and eviction-aware filtering, preload
  can increase total host-to-GPU traffic instead of reducing it.

Future preload work should instead focus on one of these safer directions:

- opportunistic/background preload only while the GPU is idle;
- previous-turn or cumulative-session profiles used before related future work;
- eviction-aware preload that refuses to displace high-value resident entries;
- explicit usefulness feedback before raising preload limits.

Resident cache preservation remains the main proven win for persistent
agent/server workloads on A100 PCIe.

## Session-Aware Local Victim Substitution

The next experiment tested a gated resident-cache eviction policy:

```text
DS4_CUDA_SESSION_AWARE_EVICTION=1
```

The policy did not introduce a new cache, pinning, preload, background work, or
new CUDA work. It kept ordinary LRU, but when two candidate victims had similar
LRU age, it preferred to keep the entry with higher session value. The value
was intentionally simple: decode hit count, plus small turn-local recency
signals.

Measured 10-turn coding-agent session with resident cache preservation enabled:

| Mode | Wall | Avg gen | Decode misses | Staged read | H2D sync |
| --- | ---: | ---: | ---: | ---: | ---: |
| preserve only | 309.16 s | 4.105 t/s | 13322 | 87.97 GiB / 41.421 s | 4.259 s |
| session-aware eviction | 309.42 s | 4.103 t/s | 13305 | 87.86 GiB / 41.058 s | 4.359 s |

Lifecycle result:

| Metric | Preserve only | Session-aware eviction |
| --- | ---: | ---: |
| later-needed after LRU | 9023 | 3369 |
| later-needed after session-aware eviction | 0 | 5637 |
| total later-needed eviction losses | 9023 | 9006 |

The policy did what it was designed to do locally: `miss_after_lru` dropped
substantially. However, the alternate victims often became useful shortly
afterward, so `miss_after_session_eviction` rose almost one-for-one. Total
later-needed eviction losses stayed essentially unchanged, from 9023 to 9006.
Wall time and throughput were unchanged.

Conclusion: local victim substitution does not solve the session working-set
pressure. The resident cache is capacity constrained for this workload, and
choosing a nearby alternate victim mostly moves the later miss from one key to
another. Future work should focus on understanding working-set size, stale-entry
aging, and whether broader capacity or phase-aware policy is needed, not on
small local LRU tie-breakers alone.
