# Decisions

## D1. CPU harness before the T4 spike

The PRD's Phase 0 risks (ALFWorld install, deterministic replay, a non-zero baseline, QLoRA on a T4) need a GPU session. This checkout implements the protocols, the state machine, and the acceptance tests those sessions will plug into.

The mock household speaks the same reset / step / replay protocol. Replaying a prefix rebuilds the scene. Invalid actions return `Nothing happens.` and do not change state. The agent observation never lists legal commands.

## D2. The mock trainer is not evidence

`HeuristicPolicy` solves the mock house when its failure probability is 0 and fails every episode when it is 1. The mock trainer moves that number. Fault injection sets it to 1, including on the half learning-rate retry, so the canary gate has a deterministic regression to reject.

None of this measures H1–H5. Those hypotheses need Qwen hidden states and ALFWorld.

## D3. One generation path

Probes are bound to an adapter id and the prompt-template hash. Loading a probe onto a different adapter raises. The GPU policy, when it exists, has to be the only code that touches the model, so training-time and serving-time features come from the same forward pass. A second inference engine is out of scope for that reason.

## D4. Hashing encoder until the library is large

Skill retrieval uses a hashed bag of tokens and maximal marginal relevance. A sentence-embedding model is a drop-in replacement behind the same store. The library cap and the injection token cap are enforced either way.

## D5. Dreams are stored without the hint

The hindsight line is visible only while a dream continuation is being sampled. The stored prompt is rendered before that line is attached. The dataset builder rejects a row whose prompt still contains it, and it rejects any row that is not marked environment-verified.
