# Operation specifications

A specification defines what to preserve. A reference driver records what a particular client does. A test compares an implementation with reviewed expectations. Differences between clients are valid when a wrapper can select the right convention explicitly.

| Operation | Scope | Upstream evidence | Implementation | Next check |
|---|---|---|---|---|
| [Threshold](operations/threshold.md) | UInt16 input, integral threshold in range, dense slices | F# chunk kernel and qim3d 1.7.0 | Rust CPU prototype | Test zero-copy output through each binding |
| Neighborhood maximum | 3 × 3 × 3 UInt16, spatial axes only | Capture qim3d reference and specify the new F# stage | Planned | Compare seams, singleton axes and partial final blocks |

For the next operation, copy the [template](operations/TEMPLATE.md), write down the smallest supported input, and add at least one failure case. Keep global memory and ownership rules in [the design](../DESIGN.md#memory).
