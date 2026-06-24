# A100 PCIe Hotset Branch

This branch starts from upstream-aligned `main` and explores an A100 PCIe
runtime direction centered on residency, locality, and decode throughput.

The goal is not to rebrand DS4, rename symbols, or carry a large divergent
runtime fork. The goal is to test small, measurable changes that keep the code
as mergeable as possible with upstream while making the hardware assumptions
explicit.

This branch intentionally preserves DS4 naming and layout to reduce merge
friction with main/upstream.

## Why This Branch Exists

The earlier A100 PCIe streaming work showed that improving the current SSD
streaming path can help, but that fine-grained decode misses remain expensive on
a discrete PCIe GPU. Even with a large expert cache and prefill seeding, decode
performance stayed far below the rates expected from an A100-class accelerator.

This branch explores a different premise: for A100 PCIe, the most important
decode optimization is to keep the useful working set resident on the GPU and
avoid host-to-device traffic in the steady state.

The working priority is:

1. minimize host/GPU traffic during decode;
2. maximize reuse of resident tensors and experts;
3. prefer throughput over maximum model size;
4. measure before changing policy;
5. keep changes small enough to review and rebase.

## Difference From a100-pcie-streaming-runtime

The `a100-pcie-streaming` experiment tried to improve DS4 while preserving the
existing streaming-first design. It added diagnostics and tested policies such
as larger automatic expert-cache budgets, prefill seeding, and batched expert
miss uploads.

Those experiments reached roughly 6 tokens/s on the tested A100 80GB PCIe
system, but the remaining bottleneck was still dominated by the cost of misses,
synchronization, and fine-grained host/device movement.

This branch starts again from `main`. It does not import those experimental
patches by default. Instead, it treats the streaming results as measurements
that motivate a residency-first design.

## A100 PCIe Premise

A100 PCIe has large, fast HBM, but it does not have CPU/GPU shared memory. Any
decode path that repeatedly misses resident data and fetches tensors over PCIe
pays a high latency and synchronization cost. This is especially visible for
MoE decode, where many small expert tensor loads can turn into thousands of
reads, uploads, and stream waits.

For this hardware profile, a better default direction is:

- identify the decode hotset;
- keep the hotset resident in HBM;
- make cold-path streaming explicit and measurable;
- avoid policies that trade steady-state throughput for maximum model size
  unless that tradeoff is requested.

## Merge Discipline

To keep this branch close to upstream:

- do not rename `ds4` symbols, files, options, or internal APIs;
- do not rebrand the project;
- do not apply broad formatting changes;
- do not move code unless the move is explicitly approved;
- prefer additive helper functions over invasive rewrites;
- gate experiments behind environment variables or narrow runtime flags;
- keep diagnostics compact and disabled by default;
- keep patches small, measurable, and easy to revert;
- document benchmark commands and observed behavior with each experiment.

## First Planned Experiments

1. Add read-only hotset accounting for routed experts during decode.
2. Measure expert reuse over longer generations and interactive sessions.
3. Estimate resident hotset sizes against practical A100 80GB memory reserves.
4. Prototype an environment-gated resident expert hotset preload.
5. Compare steady-state decode traffic with and without hotset residency.
6. Decide whether selected streaming should remain only as a cold fallback.

No optimization should be promoted from this branch without a clear measurement
showing lower decode traffic, fewer synchronization points, or higher sustained
tokens/s on the A100 PCIe reference system.
