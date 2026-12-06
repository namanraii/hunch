# HUNCH

An LLM agent that trusts its gut by day and sleeps on it by night.

By day, probes on the model's hidden states score how likely the next action is to fail. By night, the gap between that score and the real outcome decides what to replay. The agent dreams up fixes, keeps the ones the environment verifies, distills them into a skill library, and proposes a LoRA update that a canary gate can roll back.

This checkout runs that loop on a deterministic mock household, on CPU, with no model weights. It is the harness the research plan trains and evaluates. It is not an ALFWorld result.

## Status

| Piece | State |
| --- | --- |
| Wake / sleep state machine, resume, canary gate, rollback | Runs on the mock household |
| Skill library, triage, verified dreams, probe fit | Runs, with hash embeddings instead of a sentence model |
| ALFWorld, Qwen2.5-1.5B, QLoRA | Not wired. `configs/full.yaml` refuses to pretend |
| Headline numbers for H1–H5 | Not measured. Do not quote the mock success rate as a result |

The plan, hypotheses, and phase gates live in [docs/PRD.md](docs/PRD.md).

## Run the CPU loop

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m hunch run --config configs/mini.yaml --seed 0 --resume
python -m hunch report --run runs/mini_s0
```

`configs/mini.yaml` uses a heuristic that does not slip, so the gate is deterministic. `configs/c0_mini.yaml` is wake and eval only. A finished phase is skipped when you run the same command again.

Open `runs/mini_s0/dashboard.html` for the gut trace and `runs/mini_s0/cycle_000/sleep_report.md` for the night.

## Layout

```
hunch/envs        mock household, ALFWorld stub
hunch/agent       prompt template and the CPU heuristic
hunch/gut         labels, probes, calibration
hunch/wake        intervention ladder and lock-step rollouts
hunch/memory      skill store
hunch/sleep       triage, dreams, distill, train, refresh, gate
hunch/orchestrator
```

The heuristic is the only stand-in for the language model. A real run has to take hidden states from the same forward pass that produces the action. That constraint is why the transformers backend is unimplemented rather than approximated.

## Tests

```bash
ruff check hunch tests
mypy hunch
pytest
```

CI runs those three on Python 3.12. The suite stays on CPU and does not download a model.
