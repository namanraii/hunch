# HUNCH: PRD and Implementation Plan

*An LLM agent that trusts its gut by day and sleeps on it by night*

Portfolio research project · Solo build · Version 1.0 · December 2026

## 1. Executive summary

HUNCH merges two ideas into one closed-loop system.

- **Gut:** lightweight probes read a small open-weights model’s own hidden states and predict that the agent is about to fail, before it acts.
- **Sleep:** a nightly consolidation cycle in which the agent replays its day, dreams up *verified* counterfactual fixes, distills reusable skills, fine-tunes a LoRA adapter, and recalibrates its own gut.

The halves feed each other. By day the gut decides when to intervene. By night the gut’s prediction errors decide what is worth learning from. After sleep the gut is re-fitted, so intuition improves with experience.

**Setting:** ALFWorld (text-based household tasks), Qwen2.5-1.5B-Instruct in 4-bit with LoRA, a single free T4 GPU (Colab or Kaggle), zero budget.

**Outputs:** open-source repo, 90-second demo video, live dashboard, arXiv-style write-up.

**Why it stands out to recruiters**

- Interpretability, agents and continual learning meet in one measurable loop, which is rare in student portfolios.
- Every claim is backed by a controlled ablation, with 3 seeds on the headline comparisons.
- Production-minded: versioned adapters, promotion gates, automatic rollback, resumable jobs, observability.
- Reproducible on free hardware with one command per experiment.

## 2. Problem and key insight

Three gaps in today’s agents:

1. **No learning between episodes.** Most agents are stateless. Those with memory use hand-written rules for what to keep.
2. **No sense of impending failure.** Agents act with the same fluency on solid ground and on thin ice. Output-level confidence (token log-probs, verbalized percentages) is known to be poorly calibrated.
3. **Open-loop self-improvement.** Replay selection, skill writing and fine-tuning ignore what the model internally *knew* at decision time.

**Key insight: one signal, two jobs.** The gut’s unease score gates actions by day. By night, the gap between the gut’s prediction and the real outcome (call it *surprise*) prioritizes what to replay. This is analogous to how biological memory favors surprising events for consolidation; we use it as an engineering analogy only and make no neuroscience claims.

**The closed loop**

1. *Wake:* act, with the gut watching and intervening when uneasy. Log trajectories, hidden-state features and gut scores.
2. *Triage:* rank episodes by surprise and by what the gut missed.
3. *Dream:* branch from pivotal steps and let the environment verify which alternatives work.
4. *Consolidate:* skills go into a library (semantic memory); verified data goes into a LoRA update (parametric memory).
5. *Recalibrate and gate:* refit the probes on the updated model, test on a canary set, promote or roll back.

## 3. Hypotheses

- **H1 Gut works.** Linear probes on mid-to-late-layer hidden states predict (a) no-op or invalid actions and (b) eventual episode failure better than output-uncertainty baselines, including on held-out games and held-out task types.
- **H2 Gut-check helps by day.** Interventions triggered by calibrated unease raise success rate and cut wasted steps versus the same agent without them, at small extra compute.
- **H3 Sleep helps.** Success rate rises across nights and beats a non-sleeping agent given the same amount of experience.
- **H4 Coupling helps.** Gut-prioritized replay, verified dreaming and probe refresh beat random replay in improvement per episode of experience, with less forgetting.
- **H5 Intuition needs upkeep.** A probe that is not refitted after an adapter update degrades measurably (train/serve drift), which justifies the nightly recalibration step.

Negative or partial results on any hypothesis are acceptable and will be reported honestly. The write-up is structured so that each result is a finding either way.

## 4. Goals, non-goals and success metrics

**Goals**

- G1. Build a working wake/sleep agent end to end on free hardware.
- G2. Produce a calibrated, evaluated failure-prediction module (the gut) with proper controls.
- G3. Demonstrate measurable improvement across nights, with ablations that isolate each component.
- G4. Ship a polished, reproducible artifact set: repo, demo, dashboard, write-up.

**Non-goals**

- State-of-the-art ALFWorld scores. We study a small model under a tiny compute budget, on purpose.
- Frontier-model APIs in the main loop (allowed only in one clearly labelled ablation).
- Vision, multi-agent systems, RL from scratch (PPO/GRPO), hosted public services.
- Claims about general intelligence or biological fidelity.

**Success metrics** (targets are pre-registered hypotheses, not promises)

| Metric | Target | Stretch |
| --- | --- | --- |
| Probe AUROC, invalid action, held-out games | ≥ 0.80 | ≥ 0.90 |
| Probe AUROC, episode failure at step 5, held-out games | ≥ 0.70 | ≥ 0.80 |
| Probe vs best output-uncertainty baseline | +0.05 AUROC | +0.10 |
| Probe calibration (ECE) after recalibration | ≤ 0.08 | ≤ 0.05 |
| Gut-check effect (C2 vs C0), success rate | +3 pts | +6 pts |
| Wasted-step reduction (invalid or loop steps) | −20% | −35% |
| Sleep effect (full system vs night 0), after 6 nights | +8 pts | +15 pts |
| Coupling effect (full system vs random-replay sleep) | +3 pts | +6 pts |
| Forgetting on canary set across nights | ≤ 2 pts | ≤ 1 pt |
| Wall-clock for one wake/sleep cycle on a T4 | ≤ 2.5 h | ≤ 1.5 h |
| Compute cost | $0 | $0 |
| Seed-to-seed spread on headline results | ≤ ±3 pts | ≤ ±2 pts |

## 5. Audience and user stories

- **Recruiter or hiring manager** (2 minutes): sees a crisp README, a 90-second video, one headline chart.
- **Engineer or researcher** (30 minutes): reads the architecture, runs the quick demo, inspects the ablation table.
- **You, in interviews:** a story with real design decisions, real failures and real numbers.

Stories:

- As a reviewer, I can watch one episode with a live gut meter and see where the agent intervened.
- As a reviewer, I can open a sleep report and see what was replayed, what was learned, and whether the update was accepted.
- As a researcher, I can reproduce any table or figure from raw logs with one command.
- As the author, I can resume any run after a Colab disconnect without losing work.

## 6. Scope (MoSCoW)

- **Must:** ALFWorld wrapper; baseline ReAct agent; trajectory and feature logging; probe training, calibration and evaluation; gut-check controller (levels L0 to L2); sleep pipeline with triage, skill distillation, nightly QLoRA, canary gate and rollback; evaluation harness; README and demo.
- **Should:** verified dreaming; probe refresh; reflect-and-replan intervention (L3); dashboard; arXiv-style write-up.
- **Could:** DPO-based sleep using dream pairs; early abort when risk is high; a second environment (procedurally generated tool-use world) for generalization; a 3B-class model for one headline run; external-teacher distillation ablation.
- **Won’t:** multi-agent, vision, online RL, public hosting, leaderboard chasing.

## 7. Functional requirements

*Each requirement has an acceptance criterion (AC).*

**A. Environment and agent runtime**

- **FR-1 Env wrapper.** Uniform reset(game\_id) and step(action) over the ALFWorld text environment. The agent never sees admissible commands (they are used only to label invalid actions). AC: replaying a recorded action sequence reproduces identical observations on 100 games.
- **FR-2 Agent.** ReAct-style Thought/Action loop with a sliding history window, 4-bit base model plus a swappable LoRA adapter, max 40 steps per episode. AC: baseline success rate measured on dev games.
- **FR-3 Trajectory logger.** One JSONL record per episode with per-step fields (action, observation, validity, gut scores, intervention, tokens, latency, adapter and skill versions) plus fp16 feature shards for selected layers. AC: any episode can be rebuilt from logs alone.
- **FR-4 Parallel rollouts.** Run N environments in lock-step with batched generation. AC: throughput measured in Phase 0 and recorded in the compute table.

**B. Gut module**

- **FR-5 Feature extraction.** Last-prompt-token hidden states at configurable layers (pre-action features) and mean action-token states (post-action features), taken from the same forward pass used for generation. AC: features captured with under 5% latency overhead.
- **FR-6 Automatic labels.** From the environment only: no-op or invalid action (the observation is Nothing happens.), episode failure, and loop (state or action repeated inside a window). AC: zero human labeling.
- **FR-7 Probes.** Logistic-regression and small-MLP heads per label, trained with group splits by game, calibrated by isotonic or Platt scaling, stored as versioned artifacts tied to adapter id, layers and prompt-template hash. AC: loading a probe with a mismatched adapter id raises an error.
- **FR-8 Probe evaluation.** AUROC, AUPRC, ECE, precision at fixed recall, and *lead time* (steps between first alarm and failure). Baselines: mean and min token log-prob, entropy, verbalized confidence, self-consistency disagreement. Controls: shuffled labels, random features, leave-one-task-type-out. AC: a single report generated from logs.
- **FR-9 Online scoring.** Unease scores available to the controller at each step. AC: latency overhead under 5% per step.

**C. Wake controller**

- **FR-10 Intervention ladder.** L0 none; L1 skill nudge; L2 resample-and-rerank; L3 reflect-and-replan; L4 (stretch) early abort. Thresholds, hysteresis and per-episode budgets are configurable. AC: each level can be switched on or off independently for ablations.
- **FR-11 Intervention logging.** Every trigger, action taken and outcome recorded. AC: intervention rate and cost reported per condition.

**D. Memory and skills**

- **FR-12 Skill store.** SQLite plus an embedding index; schema in section 9.3. Top-k retrieval with diversity and a hard token cap on injected text. AC: retrieval latency under 50 ms on CPU.
- **FR-13 Skill lifecycle.** Create, merge duplicates, track utility, decay and prune; size cap. AC: the library never exceeds the cap and never injects more than the token budget.
- **FR-14 Provenance and readability.** Each skill links to evidence episodes and can be exported as a readable markdown page (“what the agent learned”). AC: export works for every skill.

**E. Sleep pipeline**

- **FR-15 Triage.** Compute episode and step surprise from gut scores and outcomes; select a replay set under a budget with category quotas (section 9.6). AC: selection is deterministic given a seed.
- **FR-16 Dreaming.** Restore the environment at a pivot step by replaying the action prefix, branch into alternative continuations, keep only environment-verified successes. AC: no unverified trajectory ever enters training data.
- **FR-17 Skill distillation.** Programmatic abstraction plus LLM summarization with schema-constrained output; every candidate skill is A/B-tested before promotion. AC: every promoted skill has recorded with/without results.
- **FR-18 Nightly QLoRA.** Dataset builder (verified successes, dream corrections, rehearsal data), trainer, adapter registry with lineage. AC: training fits in T4 memory and finishes within the sleep time budget.
- **FR-19 Probe refresh.** Re-extract features with the new adapter, refit probes, recalibrate thresholds, log drift. AC: probes are never served with a stale adapter.
- **FR-20 Promotion gate and rollback.** Canary evaluation after training; reject updates that regress beyond tolerance; restore the previous adapter, probes and skill library atomically. AC: a fault-injection test (deliberately corrupted data) triggers rollback.
- **FR-21 Sleep report.** Auto-generated page per night: replay set composition, dreams that succeeded, new and pruned skills, training loss, gate result, probe drift. AC: generated for every night, including rejected ones.

**F. Evaluation and experiments**

- **FR-22 Experiment runner.** Declarative configs for conditions C0 to C5 and ablations; runs N cycles; evaluates after chosen nights on fixed splits; stores raw results. AC: one command per condition.
- **FR-23 Analysis pipeline.** Scripts that regenerate every table and figure from raw logs. AC: a clean checkout reproduces the paper’s tables.
- **FR-24 Statistics.** Bootstrap confidence intervals over games, paired comparisons across seeds. AC: every reported number carries an interval.

**G. Demo and observability**

- **FR-25 Dashboard.** Episode viewer with live gut meter and intervention markers, night timeline, learning curves, skill browser. AC: runs from saved logs without a GPU.
- **FR-26 Quick demo.** A mini wake/sleep cycle using the 0.5B model and a few games. AC: completes in under 30 minutes on a free T4.

## 8. Non-functional requirements

- **Hardware envelope:** 16 GB GPU, about 12 GB system RAM, sessions that can disconnect. Base model in 4-bit NF4; fp16 compute (the T4 has no native bf16).
- **Resumability:** every pipeline stage is idempotent and writes a completion marker; any run resumes from the last finished stage.
- **Determinism:** seeded game sampling, seeded sampling in generation, pinned dependencies; seed-to-seed variance is reported, not hidden.
- **Safety of updates:** no adapter is promoted without passing the canary gate; every promotion is reversible.
- **Train/serve consistency:** one inference engine (Hugging Face Transformers) for data collection, probe training and serving, so hidden-state distributions match.
- **Quality bar:** typed Python, linting, unit tests on CPU with a mock environment, continuous integration, documented configs.
- **Observability:** structured logs, experiment tracking (local SQLite and JSONL, optional Weights & Biases), per-night reports.
- **Licensing:** permissive open-source license; check each model and dataset license before release.

## 9. System architecture

### 9.1 Overview

HUNCH has two phases that share one model, one set of probes and one skill library. A thin orchestrator runs them as a resumable state machine.

```
 +--------------------- ORCHESTRATOR (cycle state machine) ---------------------+
 |  WAKE -> EVAL -> SLEEP -> GATE -> PROMOTE or ROLLBACK -> next cycle          |
 +------------------------------------------------------------------------------+

   WAKE (day)                                     SLEEP (night)
 +-----------+ obs/act +----------------+     +---------------------------------------------+
 | ALFWorld  |<------->| Agent runtime  |     | N1 Triage       rank by surprise            |
 | env pool  |         | 4-bit base +   |     | N2 Dream        branch at pivots, verify    |
 +-----------+         | LoRA adapter   |     | N3 Distill      trajectories -> skills      |
                       +---+--------+---+     | N4 Train        QLoRA on verified data      |
        hidden states      |        ^         | N5 Recalibrate  refit probes, new adapter   |
                           v        | action  | N6 Gate         canary eval, rollback       |
                     +-----+----+   |         +----------------------+----------------------+
                     | GUT      |   |                                |
                     | probes + |---+----- refit after training -----+
                     | calibr.  |   |
                     +----+-----+   |
                          | unease  |
                     +----v---------+---+    retrieve / inject    +------------------+
                     | Wake controller  |<------------------------->| Skill library    |
                     | ladder L0..L3    |                           | SQLite + vectors |
                     +------------------+                           +------------------+

 All stages write to: trajectory store (JSONL + feature shards) -> tracker -> dashboard
```

Five memory tiers make the story concrete:

| Tier | Analogy | Implementation | Updated |
| --- | --- | --- | --- |
| Working | what you are thinking about now | prompt: task, recent history, injected skills | every step |
| Episodic | the day’s replay tape | trajectory store and replay buffer | every episode |
| Semantic | things you know how to do, in words | skill library (SQLite plus embeddings) | nightly |
| Procedural | habits in the weights | LoRA adapter lineage | nightly, gated |
| Metacognitive | the gut feeling | probes and calibrators | nightly, plus online recalibration |

### 9.2 Components and interfaces

```
hunch/
  envs/          alfworld_env.py  mock_env.py  replay.py
  agent/         policy.py  prompts.py  context.py
  gut/           features.py  labels.py  probes.py  calibrate.py  baselines.py  serve.py
  wake/          controller.py  interventions.py  runner.py
  memory/        skill_store.py  retrieval.py  abstraction.py
  sleep/         triage.py  dream.py  distill.py  dataset.py  train.py  refresh.py  gate.py  report.py
  orchestrator/  cycle.py  state.py  registry.py
  eval/          harness.py  metrics.py  stats.py
  ui/            dashboard.py
```

The core interfaces are small on purpose:

```
class Env(Protocol):
    def reset(self, game_id: str) -> Obs: ...
    def step(self, action: str) -> StepResult: ...             # obs, reward, done, info
    def replay(self, game_id: str, actions: list[str]) -> Obs: ...   # prefix replay for dreaming

class Policy(Protocol):
    def act(self, ctx: Context, want_hidden: bool = True) -> ActResult: ...
    def sample(self, ctx: Context, n: int, temperature: float) -> list[ActResult]: ...
    def embed_action(self, ctx: Context, action: str) -> Tensor: ...   # post-action features
    def reflect(self, ctx: Context, max_tokens: int) -> str: ...

class Gut(Protocol):
    def pre(self, hidden: HiddenStates) -> Risk: ...           # p_fail, p_noop, p_loop
    def post(self, feats: Tensor) -> float: ...                # p_noop for one specific action
    def refit(self, buffer: ReplayBuffer, adapter_id: str) -> ProbeArtifact: ...
```

**Design rules**

1. Modules depend on Protocols, never on concrete classes, so a mock environment and a tiny model can run the entire pipeline on CPU in CI.
2. Every stage is a pure function of (inputs on disk, config, seed). It writes outputs plus a done marker.
3. The Policy class owns the only code path that touches the GPU model. That guarantees training-time and serving-time features come from the same forward pass.

### 9.3 Data model

```
Episode:   id, game_id, task_type, split, seed, condition, cycle, adapter_id, probe_id,
           skill_version, success, n_steps, tokens_total, started_at
Step:      episode_id, t, prompt_hash, action_text, observation, is_noop, is_loop,
           gut_pre (p_fail, p_noop, p_loop), gut_post (p_noop), intervention (level, reason),
           n_candidates, tokens_in, tokens_out, latency_ms, skills_injected, feature_ref
Skill:     id, name, task_type, trigger_text, preconditions, steps (typed slots), pitfalls,
           evidence_episode_ids, created_cycle, last_used_cycle, uses, successes_when_used,
           utility_ema, embedding, status (candidate, active, pruned)
Probe:     id, adapter_id, template_hash, layers, label, kind (linear or mlp), weights_path,
           calibrator_path, thresholds, val_metrics, created_cycle
Adapter:   id, parent_id, cycle, data_manifest, train_config, train_loss,
           canary_metrics, status (candidate, promoted, rejected, rolled_back)
Cycle:     cycle_id, condition, seed, phase, adapter_id, probe_id, skill_version,
           artifacts (path + sha256), done_markers
```

**Storage:** episodes as append-only JSONL; features as fp16 NPY shards (about 12 KB per step for 4 layers at 1536 dimensions, so roughly 1 GB per 80K steps); registry (adapters, probes, skills, cycles) in SQLite; analysis tables in Parquet. Everything lives under one run directory that is synced to Drive after every stage.

### 9.4 The wake loop

```
def run_episode(env, policy, gut, ctl, skills, game_id, cfg):
    obs = env.reset(game_id)
    ctx = Context(task=obs.task, window=cfg.window)
    ctx.skills = skills.retrieve(obs.task, k=cfg.k_start)        # cheap static nudge
    for t in range(cfg.max_steps):
        res = policy.act(ctx, want_hidden=True)                   # prefill + decode, one pass
        risk = gut.pre(res.hidden)                                # p_fail, p_noop, p_loop
        d = ctl.decide(risk, ctx, t)                              # level 0..3, budget, cooldown
        action = res.action
        if d.level == 1:                                          # skill nudge
            ctx.skills = skills.retrieve(ctx.query(), k=cfg.k_nudge, avoid=ctx.recent_actions)
            action = policy.act(ctx).action
        elif d.level == 2:                                        # resample and rerank
            cands = [res] + policy.sample(ctx, n=cfg.n_cands, temperature=0.7)
            scores = [gut.post(policy.embed_action(ctx, c.action))
                      + cfg.lam * ctx.loop_penalty(c.action) for c in cands]
            action = cands[argmin(scores)].action
        elif d.level == 3:                                        # reflect and replan
            ctx.plan = policy.reflect(ctx, max_tokens=60)
            action = policy.act(ctx).action
        obs, reward, done, info = env.step(action)
        log.step(game_id, t, ctx, res, risk, d, action, obs, info)
        ctx.append(action, obs)
        if done:
            break
    log.episode_end(game_id, reward)
```

**Intervention ladder**

- **L1 skill nudge** fires when the state-level failure risk is elevated. It retrieves skills conditioned on the current observation and recent actions, then re-asks. Cost: one extra forward pass.
- **L2 resample and rerank** fires when the no-op risk of the proposed action is high. It samples a few alternatives, scores each with the post-action probe, and picks the lowest-risk one. If every candidate still scores high, it escalates to L3.
- **L3 reflect and replan** fires on loop risk or repeated L2 failures. A short (at most 60-token) plan restates the goal, lists unchecked places and proposes the next three steps.
- **L4 early abort** (stretch) stops hopeless episodes to save compute.
- **Controls:** hysteresis (separate on and off thresholds), a two-step cooldown, a cap of six interventions per episode, and an overall intervention-rate target of 25% of steps or less.

**Context management:** the prompt holds the task, the last 8 action/observation pairs, injected skills (token-capped) and an optional plan. The prompt template is hashed and recorded, because probes are only valid for the template they were trained on.

### 9.5 The gut module

**What it reads.** From the forward pass already needed for generation:

- *Pre-action features:* the hidden state at the last prompt token for a few layers spread across 50 to 90 percent of depth, concatenated and standardized (Qwen2.5-1.5B has 28 layers and 1536 hidden units, to be verified in Phase 0).
- *Post-action features:* the mean hidden state over the action tokens of a specific candidate, from one batched teacher-forced pass.

**What it predicts** (labels come only from the environment):

| Head | Input | Label | Used for |
| --- | --- | --- | --- |
| pre\_fail | pre-action | episode eventually fails | L1 trigger, triage |
| pre\_noop | pre-action | next action is a no-op (Nothing happens.) | L2 trigger |
| pre\_loop | pre-action | state or action repeats within a window | L3 trigger |
| post\_noop | post-action | this specific action is a no-op | L2 reranking |

**Training recipe.** L2-regularized logistic regression with class weights is the primary model; a one-hidden-layer MLP (256 units) is the comparator. Do a layer sweep first and choose layers on validation AUROC. All splits are grouped by game, because steps inside one episode are strongly correlated and step-level splits leak.

**Calibration and thresholds.** Fit isotonic or Platt calibration on a held-out slice. Choose each intervention threshold by target precision (for example 60 percent for L1 and 80 percent for L2), then tune on the dev games against an intervention-rate cap.

**Baselines and controls** (these decide whether the result is believable):

- Output-uncertainty baselines: mean and minimum token log-prob, entropy, verbalized confidence, self-consistency disagreement across samples.
- *Position-only* control: a probe on step index and prompt length alone, to rule out that the probe merely learned how deep into the episode it is.
- *Task-type-only* control and a shuffled-label probe (selectivity check).
- Out-of-distribution test: leave-one-task-type-out.

**Train/serve coupling (H5).** A probe is tied to an adapter id, layer set and template hash. After any adapter update the hidden-state distribution shifts, so the probe is refit (section 9.6, N5). Using one inference engine everywhere removes accidental skew.

**Extras for the write-up:** a layer-wise AUROC curve (where in the network does the model know it is about to fail?), cosine similarity between probe directions across layers, and a gallery of high-unease states for the demo.

### 9.6 The sleep pipeline

**N1 Triage (CPU, minutes).** For each episode compute the gut score g as the maximum pre\_fail over its steps. A failed episode with low g is a *blind spot*; a successful episode with high g is a *false alarm*. Build the replay set from quotas:

| Category | Definition | Quota | Why |
| --- | --- | --- | --- |
| Blind spots | failed, gut stayed calm | 35% | what the agent cannot see |
| Caught but lost | failed despite alarm and intervention | 25% | best dreaming material |
| Saves | succeeded after an intervention fired | 20% | what works under unease |
| Clean wins | succeeded, low risk | 20% | skill material and rehearsal anchors |

Rank by surprise inside each category, then round-robin across task types so none exceeds 40% of the set. The default replay budget is 60% of the day’s episodes. False alarms go straight to probe recalibration instead.

**N2 Dream (verified counterfactual replay).**

1. *Pivots:* in each failed episode take up to two pivot steps: the first no-op action, the first step where pre\_fail crossed its threshold, and the start of the first loop.
2. *Restore:* env.replay(game\_id, actions\[:t\]) rebuilds the state by replaying the valid action prefix. ALFWorld is deterministic for a fixed game file, which Phase 0 must verify.
3. *Branch:* sample 4 continuations per pivot at temperature 0.8 in three modes: plain resample, skill-augmented, and a hindsight hint (one added line saying the earlier action did not work).
4. *Verify:* run each continuation to the end (at most 25 more steps). Keep it only if the environment reports success.
5. *Write-back:* a verified dream is the original prefix plus the successful continuation. **The hindsight hint is removed from the prompt before the example is stored**, so the model learns to produce the fix without the hint. Also export preference pairs (rejected = original pivot action, chosen = first action of a verified continuation) for the optional DPO variant.
6. *Budget:* at most 150 continuations per night, stopping early after 40 verified dreams.

**N3 Distill (semantic memory).**

- *Programmatic abstraction:* from verified successes, replace object instances with typed slots (apple 1 becomes OBJ, countertop 2 becomes RECEPTACLE), collapse navigation runs, and group by task type. The majority template and its preconditions form the skill skeleton.
- *LLM pass:* given 3 to 5 trajectories sharing a template, the model fills a JSON-schema-constrained record (name, when to use, steps, pitfalls). Pitfalls are mined from no-op strings seen in failures. Small models are unreliable abstractors, so the programmatic core guarantees structure and the LLM only adds language.
- *A/B validation:* each candidate is tested on 8 training games of the matching type with and without the skill. Promote only if success with the skill is at least as high and no-op rate does not rise.
- *Maintenance:* merge near-duplicates (cosine above 0.88), decay unused skills, prune low utility, cap the library at about 60 skills, and keep injected text under 400 tokens.

**N4 Train (procedural memory).** Dataset: verified successes (loss on thought and action tokens only), dream corrections (weighted 2x), and a rehearsal slice (25 percent, sampled uniformly from earlier accepted nights). Defaults: QLoRA (NF4 with double quantization, fp16 compute), rank 16, alpha 32, dropout 0.05, all attention and MLP projections, learning rate 1e-4 with cosine decay, 2 epochs, max sequence length 1536, gradient checkpointing, paged 8-bit AdamW. Each night continues from the previous adapter; retraining from base on cumulative data is kept as a safety fallback and an ablation.

**N5 Recalibrate the gut.** Run one batched teacher-forced pass over the replay buffer with the new adapter to re-extract features, refit all probe heads, recalibrate, and recompute thresholds. Log AUROC of the old probe on new-adapter features (the drift measurement for H5). During the next wake, the first 30 episodes also update the calibrator online with conservative thresholds.

**N6 Gate.** Evaluate the candidate adapter plus skills plus probes on a fixed canary set of 100 training-split games, held out from daily sampling and from the final test splits. Use paired comparison against the previous version. Reject if success drops by more than 5 points or the no-op rate rises by more than 5 points. This is a regression alarm, not a fine-grained test: with 100 games the noise is several points, and the write-up says so. On rejection, restore the previous adapter, probes and skill library atomically, quarantine the night’s data, and retry once with half the learning rate.

### 9.7 Skill library

- **Retrieval:** a small sentence-embedding model on CPU, cosine similarity with maximal-marginal-relevance diversity, filtered by task type.
- **Injection format:** a compact block, for example: Heat then place: find the object, take it, go to the microwave, heat it while holding it, go to the target, put it down. Watch out: you must hold the object to heat it; open closed receptacles before taking.
- **Utility tracking:** an exponential moving average of success when a skill was injected, with a minimum number of uses before pruning decisions.
- **Readable export:** one markdown page per skill with its evidence episodes, which doubles as a showpiece (“what the agent learned this week”).

### 9.8 Orchestration and resumability

Each stage reads a manifest, writes its outputs and a done marker (with checksums), then advances the phase. If Colab disconnects, rerunning the same command resumes at the first unfinished stage.

```
python -m hunch.cli run    --config configs/full.yaml --seed 0 --resume
python -m hunch.cli eval   --config configs/full.yaml --cycle 4
python -m hunch.cli report --run runs/full_s0
```

```
condition: full                  # c0..c5 or an ablation name
model: {name: Qwen/Qwen2.5-1.5B-Instruct, quant: nf4, dtype: float16}
env:   {split: train, day_episodes: 150, max_steps: 40, parallel: 8}
gut:   {layers: [14, 18, 22, 25], heads: [pre_fail, pre_noop, pre_loop, post_noop], calibrate: isotonic}
wake:  {levels: [1, 2, 3], budget_per_episode: 6, cooldown: 2, tau: {l1: 0.45, l2: 0.60, l3: 0.70}}
sleep:
  replay_frac: 0.6
  quotas: {blind: 0.35, caught: 0.25, saves: 0.20, clean: 0.20}
  dream:   {max_continuations: 150, k: 4, temperature: 0.8, hints: true}
  distill: {abstraction: programmatic, summarizer: self, ab_games: 8}
  train:   {rank: 16, alpha: 32, lr: 1.0e-4, epochs: 2, rehearsal_frac: 0.25}
  gate:    {canary_games: 100, max_drop_pts: 5}
```

Layer indices and thresholds above are placeholders; the Phase 2 sweep and Phase 3 tuning set them.

### 9.9 Key design decisions

| Decision | Choice | Alternatives | Rationale |
| --- | --- | --- | --- |
| Environment | ALFWorld text | custom tool-use gym, WebShop, coding tasks | free automatic labels (no-op signal, binary success), deterministic replay for dreaming, CPU-only, six task types give natural held-out splits, recognizable to reviewers |
| Model | Qwen2.5-1.5B-Instruct, 4-bit | 0.5B for dev, 3B-class, Llama 3.2 | fits a T4 for inference and QLoRA; 0.5B used for smoke tests; final pick made in the Phase 0 pilot |
| Inference engine | Hugging Face Transformers everywhere | vLLM | hidden-state access and no train/serve skew; slower, mitigated by batching |
| Probes | linear first, MLP as comparator | deep probes | interpretable, cheap, easier to control for overfitting |
| Probe heads | pre-action state risk and post-action validity | one head | pre-action drives nudges and triage; post-action drives candidate reranking |
| Memory | skill library plus LoRA together | either alone | library is fast, inspectable, reversible; LoRA generalizes and shortens prompts; ablations isolate each |
| Skill extraction | programmatic core plus LLM wording | pure LLM | small models are unreliable abstractors |
| Dream validity | environment-verified only | self-judged | prevents self-reinforcing mistakes |
| Continual learning | continue adapter with rehearsal | retrain from base each night | cost; cumulative retrain kept as fallback and ablation |
| Update safety | paired canary gate with rollback | none | catches catastrophic regressions; tolerance set honestly for small samples |

## 10. Evaluation design

### 10.1 Research questions

- **RQ1 (H1):** how well does the gut predict no-ops, loops and eventual failure, and does it beat output-uncertainty baselines and position-only controls?
- **RQ2 (H2):** does acting on the gut by day improve success, and is the benefit due to *when* it triggers rather than just extra compute?
- **RQ3 (H3):** does nightly consolidation improve success across nights, and which memory tier (skills, weights) contributes what?
- **RQ4 (H4):** does using the gut to choose and generate training data beat random replay, per episode of experience and in forgetting?
- **RQ5 (H5):** how fast does a stale probe degrade after an adapter update, and does nightly refit fix it?

### 10.2 Splits and leakage control

- **Train pool:** the ALFWorld training games (about 3.5K; verify the exact count in Phase 0). Daily batches are sampled without replacement with a fixed seed.
- **Dev and canary:** 100 training-split games excluded from daily sampling. Used for thresholds, hyperparameters and the promotion gate.
- **Test:** valid\_seen (about 140 games) and valid\_unseen (about 134 games). Never used for any decision; evaluated only for reporting, after chosen nights.
- **Probe data:** always split by game. Out-of-distribution test: leave one task type out.

### 10.3 Conditions

| ID | Wake gut-check | Skill library | LoRA | Replay selection | Dream | Probe refresh |
| --- | --- | --- | --- | --- | --- | --- |
| C0 Base | off | off | off | none | none | none |
| C1 Memory-only | off | on | off | random | off | none |
| C2 Gut-check only | on | off | off | none | none | none |
| C3 Sleep-only | off | on | on | random | off | none |
| C4 Gut at night only | off | on | on | gut-prioritized | on | on |
| C5 Full HUNCH | on | on | on | gut-prioritized | on | on |

Optional reference: an *oracle* SFT upper bound trained on the environment’s expert trajectories. It is reported as a ceiling, never used by the agent.

**Ablations** (each removes or swaps one piece of C5):

- **A0 Random trigger:** same interventions at the same rate, but triggered at random. This isolates the value of the gut’s timing.
- **A1** no dreaming. **A2** no probe refresh (stale probes). **A3** LoRA only (no skill library). **A4** library only (no LoRA, with gut).
- **A5 Replay selection:** random vs recency vs loss-based vs gut-surprise.
- **A6 Intervention levels:** L1 only, L2 only, L3 only, all.
- **A7 Probe design:** linear vs MLP, layer choices, adding log-prob features.
- **A8** cumulative retrain vs continued adapter. **A9 (optional)** external-teacher distillation, clearly labelled as not self-contained.

### 10.4 Metrics

- **Primary:** success rate on valid\_unseen and valid\_seen after each evaluated night; area under the learning curve; episodes of experience needed to reach a target success rate.
- **Behavioral:** steps per success, no-op rate, loop rate, intervention rate.
- **Cost:** tokens per episode and GPU-seconds per episode. Report success against cost so the gut-check cannot hide as extra compute.
- **Stability:** forgetting (canary success on older task-type slices relative to the best seen), gate pass rate, rollback count.
- **Gut quality:** AUROC, AUPRC, ECE, precision at fixed recall, lead time, drift after adapter updates.
- **Memory quality:** skill count, utility distribution, dream yield (verified dreams per continuation).

### 10.5 Protocol and statistics

- **Seeds:** 3 seeds for C0, C3, C5 and the most important ablations; 1 to 2 seeds elsewhere, stated in every table.
- **Evaluation:** greedy decoding, fixed game lists, identical step caps across conditions.
- **Statistics:** bootstrap 95% confidence intervals over games (10K resamples); paired comparisons within seed; report effect sizes in points rather than leaning on p-values.
- **Pre-registration:** the three primary comparisons (C5 vs C3, C2 vs C0, C5 vs C4), all primary metrics and the stopping rule are committed to the repo (docs/PREREGISTRATION.md) before the full matrix runs. Everything else is labelled exploratory.

### 10.6 Threats to validity (stated in the paper)

- *Single environment:* generalization claims are limited; the optional second environment is the mitigation.
- *Small model and small experience budget:* conclusions may not transfer to larger models.
- *Label semantics:* Nothing happens. covers both invalid and ineffective actions. Both are wasted steps, and the paper names the label accordingly.
- *Distribution shift from interventions:* probes are first trained on un-intervened runs and then applied to intervened ones. From night 1 on, probes are trained on mixed data and drift is monitored.
- *Compute parity:* all comparisons report tokens and wall-clock.
- *Leakage:* strict splits, game-grouped probe CV, pre-registration.
- *Nondeterminism:* GPU kernels vary slightly; seed variance is reported.

## 11. Implementation plan

The plan assumes a solo build at 20 to 25 hours per week over about 8 weeks (56 days). It compresses to 6 weeks by dropping the Could items. Every spike is time-boxed to one day. Each phase ends at a **gate**: a pass/fail check with a pre-agreed fallback, so problems surface early instead of at the end.

| Week | Days | Phases | Headline output |
| --- | --- | --- | --- |
| 1 | 1–7 | P0, start P1 | spike report, CI green, env wrapper |
| 2 | 8–14 | P1, start P2 | Gut Dataset v1, C0 baseline numbers |
| 3 | 15–21 | P2, start P3 | probe results, figures F1 to F3 |
| 4 | 22–28 | P3, start P4 | C2 results, sleep plumbing started |
| 5 | 29–35 | P4 | first learning curves, rollback tested |
| 6 | 36–42 | P4 end, P5 | full HUNCH pilot, dream yield |
| 7 | 43–49 | P5 end, P6 | experiment matrix running |
| 8 | 50–56 | P6, P7 | analysis, paper draft, demo, release |

### Phase 0: Spikes and foundations (days 1 to 5)

**Goal:** retire the four risks that could kill the project: ALFWorld on Colab, deterministic prefix replay, a baseline above the floor, and QLoRA fitting on a T4.

- Create the repo, license, lockfile, pre-commit (lint, types) and a CI job that runs tests on CPU with the mock environment.
- Write a Colab/Kaggle bootstrap notebook (install, mount Drive, pull repo, run CLI). Test a deliberate disconnect and resume with a dummy stage.
- Install the ALFWorld text environment, write the env wrapper, replay 100 recorded games and confirm identical observations; time reset and step.
- Load Qwen2.5-0.5B and 1.5B in 4-bit. Run 30 games per model with the ReAct prompt; record success by task type, no-op rate, tokens per second, memory and episodes per hour.
- Capture hidden states inside the generate call; verify shapes and measure overhead.
- Run a QLoRA smoke test on 200 synthetic examples at sequence length 1536; record peak memory and step time.
- Decide the model, the task-type subset, parallel environment count and step cap.

**Deliverables:** a one-page spike report with measured numbers (these replace every estimate in section 13), repo skeleton, green CI.

**Gate G0:** deterministic replay works; baseline success is at least 5% on three or more task types (or a warm-start fix is documented); QLoRA fits with headroom; one full cycle projects to 3 hours or less.

**If it fails:** warm-start with a short SFT on about 150 expert trajectories to teach action grammar (then freeze it as adapter v0, and all later learning is self-generated); restrict to the three easiest task types; use the 0.5B model for development; as a last resort switch to the custom tool-use world.

### Phase 1: Baseline agent and data engine (days 6 to 12)

- Finalize the prompt template, history window, action parser and a safe fallback for unparseable output.
- Build the trajectory logger and feature-shard writer with schema validation and unit tests.
- Build the batched multi-environment runner (8 environments in lock-step, handling early finishers).
- Implement the label pipeline (no-op, loop, failure) and test it on scripted trajectories.
- Collect **Gut Dataset v1**: about 1,500 baseline episodes (roughly 40K to 60K steps) across all task types.
- Evaluate C0 on dev, valid\_seen and valid\_unseen.
- Ship a minimal dashboard that replays an episode from logs.

**Deliverables:** dataset v1 with manifest, C0 numbers with confidence intervals, throughput table.

**Exit check:** label sanity (no-op steps leave the state unchanged; the loop detector is manually checked on 50 cases).

### Phase 2: Gut v0, the probes (days 13 to 19)

- Layer sweep for every head; choose layers on validation AUROC.
- Train linear and MLP heads with game-grouped CV; calibrate.
- Implement all baselines and controls: log-prob, entropy, verbalized confidence, self-consistency (on a subset), position-only, task-type-only, shuffled labels.
- Leave-one-task-type-out evaluation; lead-time and precision-at-recall curves; threshold candidates.
- Interpretability plots: layer-wise AUROC, probe-direction similarity.
- Draft the paper’s gut section while the results are fresh.

**Deliverables:** probe artifacts v1, gut evaluation report, figures F1 to F3.

**Gate G1:** a probe beats the best output-uncertainty baseline by at least 0.05 AUROC on held-out games, and the position-only control stays clearly below it.

**If it fails:** try more layers, the MLP, and concatenating log-prob features. If the result is still negative, report it as a finding (hidden states did not beat output uncertainty here), build the gut as a hybrid score, and shift weight toward the sleep contribution.

### Phase 3: Wake controller (days 20 to 26)

- Implement L1 to L3 with budgets, cooldown and hysteresis; unit-test with a mock gut.
- Implement batched post-action scoring (reuse the prompt’s cached keys and values if it pays off).
- Tune thresholds on dev with an intervention-rate cap.
- Run C2, C0 and the random-trigger control (A0) on dev, then on the test splits; account for cost.
- Ablate each level; analyze 30 false-alarm episodes by hand.

**Deliverables:** C2 results, intervention analytics, figure F4.

**Gate G2:** C2 is at least as good as C0 on dev (interval not below), and the random-trigger control does not match C2.

**If it fails:** lower the intervention rate, raise precision thresholds, simplify to L2 only, and check whether sampling temperature in resampling is the culprit.

### Phase 4: Sleep v1 (days 27 to 36)

- Replay buffer and random-policy triage (this is what makes C1 and C3 possible).
- Programmatic skill abstraction, skill store, retrieval and injection; the skill A/B validation harness.
- LLM distiller with schema-constrained decoding, falling back to templates when output is invalid.
- Dataset builder, QLoRA trainer, adapter registry, resumable training.
- Canary gate with paired evaluation, rollback, and the fault-injection test.
- Orchestrator state machine and sleep-report generator.
- Dry run: 3 nights on the 0.5B model with tiny sizes to flush out plumbing bugs; then a 4-night pilot of C1 and C3 on 1.5B.

**Deliverables:** first learning curves, sleep reports, passing fault-injection test.

**Gate G3:** at least one sleep condition shows an upward trend in dev success across nights; the gate and resume demonstrably work.

**If it fails:** raise episodes per day, check loss masking and learning rate, increase rehearsal, try library-only, or narrow task diversity.

### Phase 5: Coupling, the HUNCH part (days 37 to 43)

- Surprise-based triage with category quotas.
- Dream engine: prefix replay, three branch modes, verification, hint stripping, budgets, yield logging.
- Probe refresh job, drift logging and online calibrator update.
- Export preference pairs; train the optional DPO variant if time allows.
- Integration test of a full cycle on 0.5B, then a 4-night pilot of C4 and C5 on 1.5B.

**Deliverables:** pilot curves for C4 and C5, dream-yield statistics, drift figure for H5.

**Gate G4:** the C5 pilot is at least as good as C3 on dev. If not, run quick ablations (no-hint dreams, quotas, rehearsal fraction) before the big matrix. **Code freeze** and a tagged release after this gate.

### Phase 6: Experiments (days 44 to 52)

- Commit the pre-registration document and tag the code.
- Run the matrix in priority order: (1) C0 and C2 evaluations; (2) C3, C4, C5 with seed 0; (3) seeds 1 and 2 for C3 and C5; (4) ablations A0 to A4; (5) the remaining ablations.
- Keep a run queue with auto-resume and Drive checkpoints; use Kaggle as a second lane.
- Run the analysis scripts as results arrive and investigate anomalies the same day.

**Deliverables:** raw results dataset, tables T1 to T4, figures F5 to F9.

### Phase 7: Packaging (days 45 to 56, overlapping Phase 6)

- Polish the dashboard; capture screenshots and a gallery of sleep reports.
- Record the 90-second demo and a 5-minute walkthrough.
- Write the README: hero chart, 60-second quickstart, architecture figure, results table, honest limitations.
- Write the paper (outline in section 16); line up arXiv access early because first-time authors may need an endorsement, and keep a backup venue (repo plus a preprint server).
- Release: license, adapter model cards, data card, reproducibility checklist, tagged v1.0, short post.

**Working agreements:** a decision log (docs/decisions.md) updated whenever a choice is made; an experiment log with one line per run; a Friday review that checks the current gate and the cut ladder (section 15).

## 12. Repository and tech stack

```
hunch/           source package (layout in section 9.2)
configs/         one YAML per condition and ablation
scripts/         colab_bootstrap.ipynb, kaggle_bootstrap.ipynb, run_matrix.py
tests/           unit (mock env, tiny model), integration, fault-injection
docs/            PRD.md, architecture.md, PREREGISTRATION.md, decisions.md, reports/
notebooks/       analysis notebooks that regenerate every table and figure
paper/           LaTeX sources and figures
runs/            run directories (gitignored, synced to Drive)
```

**Stack**

- **Core:** Python 3.11, PyTorch, Hugging Face transformers, peft, trl, bitsandbytes, accelerate. Optionally Unsloth for faster QLoRA if the Phase 0 test shows it is stable with hidden-state capture.
- **Environment:** ALFWorld with its TextWorld backend.
- **Probes and analysis:** scikit-learn (logistic regression, isotonic calibration), numpy, pandas, pyarrow.
- **Skills:** a small sentence-embedding model on CPU; plain numpy is enough for a library of about 100 items.
- **Constrained decoding:** a JSON-schema tool such as outlines or lm-format-enforcer (choose in Phase 4).
- **Config and tracking:** pydantic plus YAML; SQLite and JSONL; optional Weights & Biases.
- **UI:** Streamlit or Gradio.
- **Quality:** ruff, mypy, pytest, pre-commit, GitHub Actions, a lockfile (uv or pip-tools).

**Testing strategy**

- *Unit:* labels, triage, abstraction, skill store and gate logic on scripted data.
- *Property tests:* replay determinism; no unverified dream ever reaches the training set; probe loading fails on adapter mismatch.
- *Integration:* a full wake/sleep cycle with the mock environment and a tiny random model on CPU, under two minutes, run in CI.
- *Fault injection:* corrupted training data must trigger rollback; killing the process mid-stage must resume cleanly.
- *Regression:* golden episode logs that pin the logger schema.

## 13. Compute and runtime budget

Replaced by the Phase 0 Kaggle T4 measurements in `docs/SPIKE.md`. Gate G0 is **NO-GO** (replay 100/100; baseline 0/30 on both models; QLoRA 6.424/14.562 GB; measured 150-episode 1.5B cycle 4.32 h with qlora_800 and 5.30 h with qlora_1500). `configs/full.yaml` is the post-spike research config (1.5B, parallel 8, day 60, max_steps 20). The next step is the warm-start SFT plan in the spike report, not a cycle run.

Tesla T4, 14.562 GB, one GPU. Seconds per 1.5B episode at batch 8: 25.265 s (measured at 40 steps). 0.5B was 118.33 s/episode at batch 1.

| Stage | Measured on a T4 | Notes |
| --- | --- | --- |
| Day: 150 episodes, 8 in parallel | 3,789.74 s (63.2 min) | 1.5B, 40-step episodes; every episode hit the cap |
| Gut features (inline) | 0.20% extra at 1.5B | 0.5B measured −0.54% (noise); budget 5% |
| Dream: 150 continuations | 3,789.74 s (63.2 min) | same per-episode cost as the day |
| Skill A/B, 16 episodes | 404.24 s (6.7 min) | 2 arms × 8 games |
| QLoRA, 800 examples, 2 epochs | 4,021.00 s (1.117 h) | median 2.513 s/step at 1,536 tokens; real examples will be shorter |
| QLoRA, 1,500 examples, 2 epochs | 7,539.38 s (2.094 h) | same step time |
| Probe refresh | 1,033.94 s (17.2 min) | 150 × 11,044.27 prompt tokens / 1,602.26 forward tokens/s |
| Canary, 100 games | 2,526.50 s (42.1 min) | 100 × 25.265 s |
| **One full cycle (150-ep, qlora_800 / qlora_1500)** | **4.324 h / 5.301 h** | does not fit in 3 h |
| **`configs/full.yaml` cycle (60-ep, 20-step approx., qlora_800 / qlora_1500)** | **2.003 h / 2.980 h** | linear 20/40 scale of the 40-step timing; both ≤ 3 h |
| 0.5B cycle at batch 1, 150 episodes | 13.910 h | no QLoRA measured for 0.5B |

0.5B first-step parse failures were 28/30 on the T4 (NF4) versus 1/6 on the earlier CPU fp32 dry run. 1.5B first-step parse failures were 0/30, but 29/30 actions were piped template copies, and success was still 0/30.

The 6-night experiment-matrix GPU-hour estimate in the draft plan assumed a 2–3 h cycle at 150 episodes. Recompute it after the warm-start adapter is measured; do not treat the old 175 GPU-hour figure as current.

## 14. Risk register

| ID | Risk | Likelihood | Impact | Mitigation and fallback |
| --- | --- | --- | --- | --- |
| R1 | Baseline success near zero on the 1.5B model | Medium | High | warm-start SFT for action grammar, easiest task types first, choose model at G0 |
| R2 | Probes fail to beat output-uncertainty baselines | Medium | Medium | hybrid features, MLP, report as a finding, shift weight to sleep |
| R3 | Interventions hurt through false alarms | Medium | Medium | precision-based thresholds, budgets, L2 only, random-trigger control to diagnose |
| R4 | Sleep causes regression or forgetting | Medium | High | canary gate, rehearsal, lower learning rate, cumulative retrain fallback |
| R5 | Small-model skill distillation is poor | High | Medium | programmatic core, A/B validation, template fallback |
| R6 | Quota exhaustion or session disconnects | High | Medium | resumable stages, two lanes, lite matrix, 0.5B ablations |
| R7 | ALFWorld install or determinism problems | Low | High | G0 spike, pinned versions, fallback to a custom tool-use world |
| R8 | Train/serve skew or probe-adapter mismatch bugs | Medium | High | artifact binding checks, single engine, integration tests |
| R9 | Noisy canary and evaluation on small samples | High | Medium | paired evaluation, confidence intervals, lenient regression tolerance, pre-registration |
| R10 | Schedule slip and scope creep | High | Medium | gates, scope-cut ladder, Friday reviews |
| R11 | Overclaiming or irreproducible results | Low | High | pre-registration, raw logs, one-command reproduction, limitations section |
| R12 | Dreams teach dependence on the hindsight hint | Medium | Medium | strip hints before storing; evaluate with hints disabled; ablate hint mode |

## 15. Scope-cut ladder

When behind, drop in this order:

1. Second environment, DPO variant, 3B run, external-teacher ablation.
2. L4 early abort and ablations A7 to A9.
3. The third seed for headline conditions; reduce nights from 6 to 5.
4. The hindsight-hint dream mode (keep plain resampling and skill-augmented branching).
5. Live dashboard polish (keep static sleep-report pages).
6. **Never cut:** probes with controls, the canary gate and rollback, the pre-registered primary comparisons, conditions C0, C2, C3 and C5, a README with honest limitations, and the demo.

## 16. Deliverables and presentation plan

**Definition of done for v1.0**

- Every Must requirement meets its acceptance criterion; CI is green.
- A clean checkout reproduces the main results table with one command.
- The pre-registration was committed before the full matrix ran.
- README has a hero chart, quickstart and limitations; the demo video is published.
- A complete paper draft exists.

**README structure:** one-sentence pitch; hero chart (success across nights, full system against baselines); a 60-second quickstart (the 0.5B mini-cycle); architecture figure; results table with intervals; what the agent learned (skill gallery); limitations; how to reproduce.

**Demo video storyboard (90 seconds):** 0 to 10 s hook (an agent about to make a mistake and a gut meter spiking); 10 to 30 s wake (the intervention and the save); 30 to 55 s night (sleep report: replayed, dreamed, learned, gate passed); 55 to 75 s results (learning curve and the ablation bar chart); 75 to 90 s how to run it and what is next.

**Paper outline:** abstract; introduction; related work (survey and verify citations first: Reflexion, ExpeL, Voyager, Agent Workflow Memory, STaR and ReST-style self-training, hidden-state probing for truthfulness and uncertainty, experience replay and sleep-inspired consolidation); method (gut, wake, sleep); experimental setup; results (gut, wake, sleep, coupling, ablations); analysis (skills learned, failure cases, probe drift); limitations and ethics; conclusion; appendices (prompts, hyperparameters, compute).

**Figures and tables**

- F1 layer-wise probe AUROC. F2 probe versus baselines and controls. F3 reliability diagrams. F4 gut-check effect against cost. F5 learning curves across nights. F6 replay-selection ablation. F7 forgetting on the canary set. F8 stale versus refitted probes. F9 dream yield.
- T1 conditions. T2 main results. T3 ablations. T4 compute.

**Resume bullet templates** (fill in measured numbers only):

- Built HUNCH, a self-improving LLM agent with hidden-state failure probes (AUROC \_\_ on held-out games) and a nightly replay, dream, distill and LoRA consolidation loop; raised ALFWorld success from \_\_% to \_\_% on a free T4.
- Designed a gated continual-learning pipeline with versioned adapters, canary evaluation and automatic rollback; zero regressions shipped across \_\_ nights.
- Showed that gut-prioritized replay beats random replay by \_\_ points at equal experience (3 seeds, 95% CI).

**Interview talking points:** why linear probes first and what the position-only control caught; the train/serve skew insight (probes must be refit after every adapter update); why dreams must be verified by the environment; how the gate was designed for small samples; what failed, what you cut and why; what you would do with 10x compute.

## 17. Assumptions and open decisions

1. **Environment (decided on your behalf):** you were unsure, so this plan uses ALFWorld. It gives free labels and deterministic replay, and it is a recognized benchmark. Tell me if you would rather use a coding or tool-use world; sections 9.6 and 10 change the least when the labels stay environment-verifiable.
2. **Model:** Qwen2.5-1.5B-Instruct is the working choice, confirmed or replaced at Gate G0. Check each model’s license before release.
3. **Effort and timeline:** solo, 20 to 25 hours per week, about 8 weeks. Dates shift with your schedule.
4. **Publication:** arXiv may require an endorsement for first-time authors; plan that early and keep a backup venue.
5. **Name:** HUNCH is a working title; check for clashes before publishing.
6. **Optional extras:** whether to include the DPO variant and a second environment depends on how Gate G3 goes.

## Appendix A. Prompt templates

**Agent prompt**

```
You are an agent in a household text world. Goal: {task}
Skills you may use:
{skills_block}
Recent history:
{history}
Reply with one line of thought and one action in this format:
Thought: <short reasoning>
Action: <one command, for example: go to countertop 1 | take apple 1 from countertop 1 | open fridge 1 | heat apple 1 with microwave 1 | put apple 1 in/on countertop 1>
```

**Reflect prompt (L3)**

```
Restate the goal in one sentence. List the places you have not checked yet. Propose the next three actions. Be brief.
```

**Hindsight hint (dreaming only, stripped before training)**

```
Note: at this point the action {bad_action} did not work. Try something different.
```

**Skill distiller (schema-constrained output)**

```
These successful trajectories share one template. Write one skill as JSON with fields: name, when_to_use, steps (short imperative strings that use the slots), pitfalls (list). Use only information present in the trajectories.
```

## Appendix B. Glossary

| Term | Meaning |
| --- | --- |
| Gut | calibrated probes on the model’s hidden states that predict failure |
| Unease | the gut’s risk score at a decision point |
| Wake | the phase where the agent acts, with gut-check interventions |
| Sleep | the nightly consolidation phase (N1 to N6) |
| Dream | a verified counterfactual continuation from a pivot step |
| Pivot | the step in a failed episode where the agent went wrong or the gut first spiked |
| Surprise | the gap between the gut’s prediction and the outcome |
| Skill | a distilled, reusable procedure stored in the library |
| Canary set | fixed held-out games used to gate each update |
| Cycle | one wake phase plus one sleep phase |
