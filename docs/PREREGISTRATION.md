# Pre-registration

Status: the comparisons below are fixed before the GPU matrix runs. No ALFWorld numbers exist yet. Filling this file with mock-household scores would violate the point of pre-registration.

## Primary comparisons

1. C5 (full HUNCH) vs C3 (sleep with random replay, no gut).
2. C2 (gut-check only) vs C0 (base agent).
3. C5 vs C4 (gut used at night but not during the day).

## Primary metrics

- Success rate on `valid_unseen` and `valid_seen` after each evaluated night.
- Area under the learning curve.
- Episodes of experience to reach a target success rate.
- No-op rate, loop rate, intervention rate.
- Tokens and GPU-seconds per episode, reported next to success.
- Probe AUROC, AUPRC, ECE, and lead time on held-out games.
- Forgetting on the canary set.

## Statistics

Bootstrap 95% intervals over games. Paired comparison within a seed. Effects reported in points. Three seeds for C0, C3, C5, and the main ablations. One or two seeds elsewhere, stated in the table.

## Stopping

The matrix stops when the pre-registered comparisons have three seeds, or when the scope-cut ladder in the PRD drops the third seed and says so in the paper. Exploratory ablations are labelled exploratory.

## Not registered as success

A higher success rate on the mock household. A probe that fits hash embeddings of the heuristic's prompt. Any run that used the fault-injection adapter.
