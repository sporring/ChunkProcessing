# Operation name

**Status** — Proposed. Name the initial supported subset and any intentional exclusions.

## Client behavior

| Client and pinned revision | Entry point | Defaults, output and failure behavior |
|---|---|---|
| StackProcessing | To record | To record |
| qim3d | To record | To record |

## Numerical contract

Specify axis order, active axes, components, dtype, permitted strides, parameter domain, boundary policy, rounding and comparison tolerances. Identify decisions that belong in the adapter.

## Region and memory contract

Given an output region, state the required input region, halo on each side, valid output, workspace bound and number of passes. Identify supported [window layouts](../../DESIGN.md#one-operation-on-a-chunk-or-a-list) and any dependencies across faces, edges and corners. Define buffer ownership, aliasing, mutation and behavior on invalid input.

## Evidence

Link the reference drivers and independent expectations. Include a small hand-computable case, a boundary case and a rejected input. Compare at least two partitionings, including a partial final block. Record unsupported cases that still use the client implementation.
