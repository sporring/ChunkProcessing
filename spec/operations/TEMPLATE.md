# Operation name

**Status** — Proposed. Name the initial supported subset and any intentional exclusions.

## Client behavior

| Client and pinned revision | Entry point | Defaults, output and failure behavior |
|---|---|---|
| StackProcessing | To record | To record |
| qim3d | To record | To record |

## Numerical contract

Check [scalar type coverage](../scalar-types.md) in Rust and each binding. Specify coefficient, accumulator, result and scratch types, overflow and NaN rules. Give a numerical or performance reason for exclusions.

Specify axis order, active axes, components, dtype, permitted strides, parameter domain, boundary policy, rounding and comparison tolerances. Identify decisions that belong in the adapter. Justify the [standalone default](../../DESIGN.md#choose-defaults-for-speed-and-bounded-memory) using throughput and live memory, including retained neighbors. Give an edge example that distinguishes any supported boundary choices.

## Region and memory contract

Given an output region, state the required input region, halo on each side, valid output, workspace bound and number of passes. Identify supported [window layouts](../../DESIGN.md#one-operation-on-a-chunk-or-a-list) and any dependencies across faces, edges and corners. Define buffer ownership, aliasing, mutation and behavior on invalid input.

Specify how the caller obtains the required support. List the input and destination layouts separately for Rust and each binding. Where applicable, cover dense, singleton and independently owned chunks, caller-provided scratch and [individually callable passes](../../DESIGN.md#destinations-and-callable-passes). For pointwise work, specify the active spans. For global operations, state which dependencies require the full domain or a particular merge order.

## Evidence

Follow the [acceptance criteria](../numerics.md#acceptance-evidence).
Give the independent calculation and the expected value before and after
conversion. Link the optional comparison drivers. For each intentional
difference record the reference version, platform, observed value,
mathematical justification and consumer impact.

Include a small hand-computable case, a boundary case and a rejected input. Compare at least two partitionings, including a partial final block. Vary input splits, output splits and call granularity independently where supported. Check the singleton fast path, borrowed addresses, destination guards and workspace bound. Record unsupported cases that still use the client implementation.
