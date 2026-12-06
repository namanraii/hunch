# Architecture

The module map and the wake/sleep diagram are in [PRD.md](PRD.md) section 9. This note only records how the CPU checkout maps onto that design.

- `Env.replay` rebuilds a game from an action prefix. Dreaming uses it. The mock implementation is tested on 100 games.
- `HeuristicPolicy` implements `Policy`. `TransformersPolicy` raises, on purpose, until hidden states can be read from the generation pass.
- `ColdGut` scores zero so the ladder stays quiet before the first probe fit. `ServingGut` refuses a probe whose adapter id or template hash does not match.
- Each phase writes outputs and a `DONE` file with checksums. A directory left without `DONE` is deleted and run again.
- The canary gate compares the candidate adapter, probes, and skill library with the previous snapshot on the same games. Rejection restores the skill snapshot and leaves the previous adapter in place. The night is still reported.

`configs/full.yaml` is the research configuration from the PRD. It is not runnable in this checkout.
