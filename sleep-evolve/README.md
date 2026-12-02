# sleep-evolve

Tests **sleep-time consolidation** for LLM-driven evolutionary program search (AlphaEvolve-style)
on problems from [google-deepmind/alphaevolve_repository_of_problems](https://github.com/google-deepmind/alphaevolve_repository_of_problems).

An agent proposes programs, an evaluator scores them, and every step is logged. Every so often a
**sleep** phase rewrites the run history into a compact consolidated block, which the agent reads
in place of the raw history. Sleep policies are compared at a **matched total token budget**: sleep
tokens and agent tokens draw from the same `Budget`.

Real evaluators exist for problems 7 (difference bases), 36 (circle packing), 50 (max/min distance
ratio) and 59 (no-isosceles grid subsets); each reproduces its published AlphaEvolve construction
(see `verify_problem`). Everything else is mocked.

## Setup

```bash
uv sync                      # Python 3.11, installs deps + pytest
cp .env.example .env         # then fill in LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
```

The LLM is any OpenAI-compatible endpoint, configured **only** by `LLM_BASE_URL`, `LLM_API_KEY`
and `LLM_MODEL`. The endpoint must return the `usage` field: token counts are never estimated.

## Commands

```bash
uv run pytest                                                         # tests
uv run python -m scripts.run_one --config configs/mock.yaml --mock-llm  # local mock run
uv run python -m scripts.run_one --config configs/example.yaml          # real p36 run
uv run modal deploy infra/modal_vllm.py                                  # optional vLLM endpoint
uv run modal deploy infra/modal_eval.py                                  # optional remote evaluators
uv run modal run scripts/run_matrix.py --config configs/example.yaml \
    --problems 36 --policies no_sleep,summarize --seeds 0,1,2            # matrix on Modal
```

Each run writes `runs/<run_id>/history.jsonl`, `summary.json` and `best_program.py`.

## Layout and contracts

| Path | Role |
|---|---|
| `evaluators/base.py` | `EvalResult`, `Evaluator` protocol, subprocess sandbox (`run_program`), `normalized_score` |
| `evaluators/mock.py` | problem 0: cheap quadratic for tests |
| `evaluators/p36_circle_packing.py` | problem 36: 26 circles in the unit square, max sum of radii |
| `evaluators/p7_difference_bases.py` | problem 7: integer set B covering differences 1..n, min \|B\|²/n |
| `evaluators/p50_max_min_ratio.py` | problem 50: 16 planar points, min (max/min pairwise distance)² |
| `evaluators/p59_no_isosceles.py` | problem 59: largest isosceles-free subset of the 64x64 grid |
| `llm/client.py` | `LLMClient.complete(messages, *, role, max_tokens)`: the only path to the API |
| `llm/mock.py` | deterministic mock transport with fixed usage |
| `harness/budget.py` | `Budget`: one total for agent + sleep, raises `BudgetExhausted` |
| `harness/logging.py` | JSONL history schema (read by sleep policies and analysis, never by the agent) |
| `harness/program_db.py` | all programs; parent = best w.p. 0.7, else uniform over the top 10 |
| `harness/loop.py` | the evolution loop |
| `harness/config.py` | `RunConfig` (YAML) |
| `sleep/` | `SleepPolicy` protocol; `NoSleep`, `Summarize`, `SleepLite`, `FullSleep` |
| `sleep/memory.py` | `MemoryStore`: typed items (goal/rule/fact/skill/dead_end), statuses, decay/evict/merge, `save_state`/`from_state` cross-run persistence |
| `sleep/replay.py` | paired A/B replay: control vs treatment through the sandbox, difference decides the claim |
| `sleep/dreamer.py`, `sleep/dream_io.py`, `sleep/insight_validator.py` | REM dreaming: seeded recombination of memory into hypotheses; each is validated by an A/B sandbox test before it can become verified (see below) |
| `sleep/trainer.py`, `infra/modal_train.py` | parametric learning: collect training examples from validated discoveries, LoRA spec, Modal GPU job, checkpoint registry with promote-only-if-better |
| `harness/evals.py` | `EvalBudget` + `CountingEvaluator`: every evaluator call (steps, replays, dream tests) counted by role; optional shared `max_evaluations` |
| `infra/modal_eval.py` | evaluators on Modal CPU; `ModalEvaluator` |
| `infra/modal_vllm.py` | vLLM OpenAI-compatible server on Modal (model from `serve:` in config); `SERVE_RUNTIME_LORA=1` for runtime adapter loading |
| `sleep/lora.py`, `llm/vllm_lora.py` | Qwen + LoRA track: in-run LoRA training, A/B-gated hot swap, rollback; vLLM runtime adapter load/unload |
| `scripts/run_one.py`, `scripts/run_matrix.py` | single run; problems × policies × seeds fan-out |

### Design decisions worth knowing

- **Sandboxing.** A candidate program defines `construct()`. It runs in a fresh `python -I`
  subprocess in a temp dir, with a hard timeout that kills the whole process tree. Only the JSON
  return value comes back, and scoring happens on data in the parent. Program code never runs in
  the harness process.
- **Budget semantics.** Before each call, the client refuses if nothing remains and caps
  `max_tokens` at what remains. After the call, it charges the API-reported usage. If that pushes
  the total over the limit, the tokens are still recorded (`overshoot`), the response is
  **discarded**, and the run stops. No output generated past the budget ever affects a run;
  overshoot is at most one call's prompt.
- **No bypass.** The Budget belongs to the `LLMClient`, the loop reads it from `llm.budget`, and
  a test fails if any module other than `llm/client.py` imports `openai`.
- **Tokens in the log are cumulative** (`agent_tokens`, `sleep_tokens` at the time of the line).
  Each line also carries a `details` dict (evaluator details, or the sleep policy and block).
- **Sleep timing.** `should_sleep(step, history)` is checked right after step `step` is logged. A
  sleep line carries that step number, and the new block applies from step `step + 1`.
- **Invalid scores** are `-inf` internally and `null` in JSONL.
- **Normalized score** is `score / best_known` for maximization problems, and
  `best_known / score` for minimization problems (scores negated), so 1.0 always means "matches
  best known". Use `evaluators.base.normalized_score`.
- **p36** uses the notebook's verification logic with a 1e-9 tolerance on containment and overlap.
  `best_known = 2.6359830849176067` is the sum of AlphaEvolve's n=26 construction
  (`tests/data/p36_alphaevolve_n26.json`, copied from the notebook).

- **Model name.** The harness calls `LLM_MODEL`. The config's `model` is recorded in the summary,
  with a warning if it differs. `serve.model` is what `infra/modal_vllm.py` deploys.

## Edit formats (`edit_mode`)

The agent replies with a full rewrite (a ```python block) or SEARCH/REPLACE diffs against the
parent (`harness/edits.py`, aider/OpenEvolve format):

```
<<<<<<< SEARCH
(lines copied exactly from the parent)
=======
(replacement lines)
>>>>>>> REPLACE
```

Every block must match the parent exactly once (exact whole-line match first, then a
trailing-whitespace-only fallback). `full` (default, and what the `*_openai.yaml` configs use:
gpt-5-nano failed 33-40% of its diffs) is the original behavior; `diff` accepts diffs only;
`auto` makes diffs the default and allows a full rewrite only with a `FULL_REWRITE_REASON:` line,
which is logged and counted.

**SEARCH copy fidelity.** Whenever a reply contains SEARCH blocks, `search_copy_fidelity` measures
how faithfully each one was copied from the parent: `exact`, `whitespace` (identical once lines
are stripped), `near` (not found, but best window similarity >= 0.9), or `miss`, plus a mean
`search_copy_score` (1.0 = exact copy). It is a measure only and never changes whether a diff
applies. Per step: `search_blocks`, `search_blocks_exact`, `search_blocks_near`,
`search_copy_score`; per run: `summary.metrics.edits.search_*`. Use it to judge whether a model is
capable of diffs before switching a config to `auto`. A failed diff
is an invalid step (`diff_error`, counted as fatigue sloppiness), never a crash — except that in
`auto` mode a fenced full program in the same reply is used instead (kind `full`, `diff_error`
records the failed diff, `metrics.edits.diff_salvaged` counts it). If the parent had to be
truncated to fit the context cap, that step is full-rewrite only: a diff is rejected but a fenced
program in the same reply is still used. The logged `program` is always the full resulting
program. `edit_mode` is part of the agent, so the drift check forces it to be identical in every
arm (GEPA arms use gepa's own proposer and ignore it).

Sleep is diff-first too: replays and dream tests use control `{"base": "<program id>"}` plus
treatment `{"diff": ...}` (`sleep/program_ref.py`), so a treatment differs from its control by
exactly the claimed change; full programs are a fallback with a reason. Sleep prompts show a
capped set of exact base programs (`base_programs`, `base_program_chars`) and reference everything
else by id. Per-step fields: `edit_mode`, `edit_kind`, `diff_blocks`, `diff_lines_changed`,
`diff_error`, `parent_truncated`, `full_rewrite_reason`; per-run totals in `summary.metrics.edits`.

## REM dreaming and parametric learning

FullSleep's REM pass (plateau / exhausted fatigue tier) can dream: `sleep/dreamer.py` samples
memory items with a seeded explore/exploit mix and asks the sleep model to recombine them into
**hypotheses** — associations, counterfactuals, extrapolations — each citing its source ids.
A dream is never trusted: `sleep/insight_validator.py` turns each testable hypothesis into the
same paired A/B sandbox test the consolidator uses. Confirmed -> added as a `verified` skill
(source `dream`, evidence `d<step>.<i>`); refuted -> stored refuted; uncertain or untestable ->
`tentative` at best. Validation evals are charged to the run's shared `EvalBudget` under the
sleep role, capped per pass by `dream_evals`, and dreaming is skipped below
`dream_min_budget_tokens` remaining budget.

Ladder arms (`harness/baselines.py`): `summarize`, `dream_unvalidated` (dreams enter memory
untested), `dream` (validation on), `dream_distill` (dream + `memory_path`: the store persists
across runs/problems so validated discoveries accumulate). Example matrix:
`configs/dream_openai.yaml`.

Level-2 (weights): `sleep/trainer.py` turns verified items and best programs into SFT examples
and builds a training spec; `scripts/distill.py` is the offline entrypoint
(`--history` + `--memory` -> spec.json; `--register-only` files the adapter in a
`CheckpointRegistry`). `infra/modal_train.py` runs the actual LoRA job on Modal GPU
(`uv run modal run infra/modal_train.py --spec-path spec.json`, adapter ->
`sleep-evolve-adapters` volume); `CheckpointRegistry` promotes an adapter only on a measured
improvement and keeps rollback history. `infra/modal_vllm.py` serves a promoted adapter with
`SERVE_LORA=<adapter_id>` (vLLM `--enable-lora`); the base model stays reachable at its own
name for champion/challenger runs. Inference APIs never change weights — this pipeline is the
only weight-update path.

## Qwen + LoRA track (`configs/lora_qwen.yaml`)

A separate experiment, **not comparable to the gpt-5 runs**: the agent is an open-weights model
(Qwen3-8B) served by vLLM on Modal, and sleep periodically trains a LoRA adapter on the run's own
validated discoveries, then hot-swaps it in for later agent steps. Arms (`harness/baselines.py`):
`qwen_no_sleep` (same model, no memory), `qwen_dream` (same model and sleep, **no LoRA**: the
control for the LoRA arm) and `qwen_dream_lora` (`qwen_dream` + `lora_train: true`; the drift check
asserts this is its only difference). These arms require `gpu_track:` in the config, and
`lora_train` is refused in any arm that does not declare it.

One training event (`sleep/lora.py`, FullSleep `lora_train: true` + the shared `lora:` block), at
an eligible sleep depth (`train_on`), cadence (`every_k_sleeps`, `min_steps_between`) and at most
`max_trainings` per run:
1. collect SFT examples from verified memory (dream-derived included) and the best distinct valid
   programs (`sleep/trainer.py collect_examples`); fewer than `min_examples` -> skipped;
2. charge-check the budget (below), launch through the `LoraTrainer` protocol
   (`ModalLoraTrainer`: `infra/modal_train.py`'s `train` looked up by name, then a runtime load into
   vLLM; `MockLoraTrainer` offline);
3. register the adapter in a `CheckpointRegistry` (the base model is registered first, so rollback
   can always return to it);
4. validate with a small paired A/B: for `ab_pairs` parents, the current agent model and the
   candidate each propose one program from the exact agent prompt (no recent steps), through
   `LLMClient` with role `sleep`; both are evaluated through the sleep-tagged evaluator, so the
   evals count in the `EvalBudget` under the sleep role;
5. promote through `CheckpointRegistry.promote_if_better` on the A/B win rates (default: wins >
   losses). Only a promoted adapter changes the agent: the loop reads the policy's `agent_model`
   after each sleep and calls the agent through `LLMClient.with_model(adapter_id)` (vLLM serves an
   adapter under its id). A rejected adapter is unloaded.

Rollback: `rollback_window` agent steps after a promotion, a drop of more than
`rollback_valid_drop` in the valid-program rate (vs the window before) restores the previous
champion, ultimately the base model (explicit champion stack + `CheckpointRegistry.restore`).
Every event is logged in the sleep line's `details.lora` (history.jsonl); `summary.metrics.lora`
has per-run totals: trainings, promotions, rejections, rollbacks, train_examples, train_tokens,
gpu_seconds, est_dollars, A/B pairs and evals, the final agent model, and all events (including
one cut short by BudgetExhausted, which never reaches a sleep line).

**Budget accounting.** Training is not an LLM call, so it never goes through `LLMClient`; it is
charged with `Budget.check_training` / `Budget.charge_training`, which mirror the LLM rules:
before the job, BudgetExhausted if nothing remains (and the job is skipped when its tokens do not
fit in `remaining - min_budget_tokens`); after it, the tokens are added to the **sleep** role's
total, and an overshoot is recorded and raises BudgetExhausted, discarding the adapter. Tokens =
(tokens of every message of every example + `message_overhead_tokens` per message) x epochs,
counted with the harness's proxy counter (`count_tokens`, ceil(utf8 bytes / 3)), which over-counts
Qwen's tokenizer on code (conservative); a trainer that reports an exact `train_tokens` is charged
that instead. So the LoRA arm pays for its training out of the same matched token budget as its
agent and sleep calls. Training tokens stay out of the API usage ledger (`Budget.calls`,
`usage_breakdown`, which is what gets priced) and appear as `training_tokens` / `training_runs`
in `summary.budget` (only for runs that trained). GPU seconds and estimated dollars
(`harness/cost.py GPU_HOURLY_USD`, marked estimates) are recorded separately, never as tokens.

**Runtime adapter loading.** `SERVE_RUNTIME_LORA=1 uv run modal deploy infra/modal_vllm.py`
starts vLLM with `--enable-lora` and `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`; `llm/vllm_lora.py`
posts to `/v1/load_lora_adapter` (`/adapters/<id>`) and `/v1/unload_lora_adapter`, no redeploy.
The container reloads the adapters volume every `SERVE_LORA_RELOAD_S` (default 30) so newly
committed adapters become visible (the loader retries meanwhile), and is pinned to one container,
because runtime-loaded adapters live in a single vLLM process.

**Cost pre-flight.** Self-hosted tokens are priced at 0 in the config; `scripts/run_matrix.py`
adds Modal GPU dollars: serving (runs x `serve_hours_per_run` + one idle tail, at `serve.gpu`) plus
training (`max_trainings` of each `lora_train` arm x `train_minutes_per_training`, at
`gpu_track.train_gpu`). With no other cap, this track's cap is $10.

```bash
LLM_MODEL=Qwen/Qwen3-8B uv run python -m scripts.run_matrix --config configs/lora_qwen.yaml --estimate-only
```
