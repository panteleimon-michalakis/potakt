# Potakt

[![CI](https://github.com/panteleimon-michalakis/potakt/actions/workflows/ci.yml/badge.svg)](https://github.com/panteleimon-michalakis/potakt/actions/workflows/ci.yml)

Potakt is an open-source platform for *decision agents*: AI agents that turn requirements written in
plain language (English or Greek) into a verified, explainable decision model, solve it with real
optimization solvers, explain the result, answer "what-if" questions, and publish a decision only after
a human approves it. **The LLM understands, the solver guarantees, the human decides.**

## Status

**Early development (Phase 0).** What exists today:

- the **Decision Model** (schema version 0.2): typed JSON validated structurally and against the CSV
  data it binds, with every issue reported as a JSON pointer and a message;
- the **independent checker**, which scores any solution against a model (hard and soft score, per-rule
  violations) without trusting whoever produced it;
- the CLI commands **`potakt validate`**, **`potakt check`** (exit code 0 feasible, 1 invalid input,
  3 infeasible) and **`potakt schema`** (`--solution` for the solution schema).

A pre-registered validation corpus for the Phase 0 experiment (10 scenarios, six of them in Greek) and
its comparison metric exist under [`docs/validation/`](docs/validation/) and in
[ADR-0007](docs/adr/0007-phase-0-validation-protocol.md); no LLM results exist yet.

**Phase 0 evaluation.** The Test A harness (ADR-0007 §7) is pre-registered. `potakt eval run` is
the only command that sends prompts to the model APIs, and `potakt eval preflight` the only other
one that calls them (free, read-only); the owner runs both by following
[`docs/validation/test-a-runbook.md`](docs/validation/test-a-runbook.md):
- `potakt eval preflight --model ID` checks the key and the model before a paid run with free,
  read-only calls (Claude: `GET /v1/models/<id>` and one page of the batch list; Gemini:
  `GET /v1beta/models/<id>`), with the key from the same variable as `eval run`; no prompt is
  sent and nothing is written; for Claude it also compares the laptop clock with the API's
  `Date` header (more than 2 minutes apart fails); it prints one line per check and fails only on
  a definite contradiction, a field the API does not report being shown as `not reported` (the
  model id must be reported and must match) (exit code 0
  every check passed, 1 a failed check (`preflight failed: <check>: <reason>`), missing or
  invalid key, a request that failed after its retries, an unexpected error (its type only) or
  interrupted, 2 usage error, also for an unregistered model id);
- `potakt eval run --model ID [--runs DIR] [--corpus DIR] [--poll-seconds N] [--yes] [--release
  BATCH_ID] [--repair | --repeat K] [--dev]` first checks the prompt file and the schema section
  against the SHA256 values pinned in
  ADR-0008 Appendix A, which revises ADR-0007 §7 (and stops if one differs); without `--yes` it
  prints the plan (pending and recorded scenarios, an open or held batch or an unconfirmed create
  request, a lock, the cost upper bound; for Gemini $0 only if the key's project is on the free
  tier) and sends nothing; with `--yes` it reads the key from `POTAKT_ANTHROPIC_API_KEY` (Claude
  models, Message Batches API) or `POTAKT_GEMINI_API_KEY` (`gemini-3.8-flash`), records every
  pending scenario under `docs/validation/runs/test-a/<model>/` (`request.json`, `response.json`,
  `candidate.txt`, `comparison.json`, for Gemini `received.json` with the time each answer
  arrived, and for Claude models `batches.json`, which keeps each ended batch's `ended_at`, and
  `batch-<id>.results.jsonl`) and prints the summary; a Claude run first compares the laptop clock
  with the API's and stops, sending nothing, if they differ by more than 2 minutes;
  `claude-opus-5-5` runs only after `claude-haiku-5-5` has a complete run, and the same command
  again resumes, also after an interrupted batch creation, which it reconciles before sending
  anything; a batch whose results need the reviewer is held (also for a result error that a repeat
  cannot fix), and every run stops until `--yes --release <id>` after the reviewer's decision, which
  first records what the batch's kept results hold; a run never sends a scenario whose earlier
  answer could not be saved (`response.json.tmp`); each request is checked, when it is built and
  before anything is sent, against the SHA256 that the harness pins for that scenario and model (the
  dry run too); before the first batch of a Claude model it waits until two minutes after it started
  and stops, sending nothing, if the workspace has a batch that is not cancelled, is in no
  `batches.json` and is not in `<runs>/acknowledged-batches.txt`; one `--yes` run at a time (the
  lock file `<runs>/.eval-run.lock`); after a Claude run that made an API call other than the clock
  check and was not interrupted it runs a check for unrecorded batches after the run (up to five
  minutes) and names any batch that no run recorded, without changing the exit code; a Claude
  scenario without an answer after four batches is sent once more at least 24 hours after the
  fourth, and after a fifth it counts as an invalid candidate (`unanswered.json`, ADR-0008 D6);
  with `--repair`, only after the model's first run is complete, it sends one repair request per
  invalid candidate whose answer holds text (ADR-0008 D7), records under
  `<runs>/repair/<model>/` and prints the `eval repairs` report; with `--repeat K`
  (`claude-opus-5-5` only, K = 2 after its complete first run, then K = 3 after repeat 2) it sends
  the pinned first requests again as draw K under `<runs>/repeat-<K>/claude-opus-5-5/` (ADR-0008
  D8); none of these changes the gate; with `--dev` it runs the development set instead
  (`docs/validation/dev/`, recorded under `docs/validation/runs/dev/round-1/`, ADR-0008 D1), and
  until the commit tagged `phase0-freeze` a `--yes` run without `--dev` sends nothing (exit code
  0 all recorded or plan printed, 1 run stopped, a held batch, missing or invalid key, order
  refused, another run active, a `--release` of a batch that is not held, an unknown batch in the
  workspace, a request that differs from its pin, a corpus `--yes` run before the freeze, a
  scenario or runs directory of the other set, missing directory, a corpus without a scenario, an
  unexpected error (its type only) or
  interrupted, 2 usage error, also for an unregistered model id, `--release` without `--yes`,
  `--repeat` for another model than `claude-opus-5-5`, or `--repair` with `--repeat`).

The other commands are offline: none of them calls a model or needs credentials; with `--dev`,
`eval summary`, `eval rescore`, `eval repairs` and `eval draws` read the development set by default
(`docs/validation/dev`, `docs/validation/runs/dev/round-1`, ADR-0008 D1):
- `potakt eval prompt <scenario dir> [--model ID]` prints the exact JSON request payload for one
  scenario; the registered models are `claude-haiku-5-5`, `gemini-3.8-flash` and `claude-opus-5-5`
  (exit code 0 printed, 1 invalid scenario, 2 usage error, also for an unregistered model id);
- `potakt eval compare <scenario dir> <candidate file>` validates a candidate against the
  scenario's CSV files only and prints its comparison with the truth (exit code 0 for valid and
  invalid candidates alike, 1 invalid scenario or unreadable file);
- `potakt eval summary <model runs dir> [--corpus DIR] [--json] [--dev]` summarizes one model's
  recorded runs at the batch prices, with how the answers stopped and the scenarios still missing;
  it is complete only when every scenario of its corpus is scored, ten or, with `--dev`, three (exit
  code 0 printed, 1 missing directory or an unreadable record). Without changing the gate it also
  shows one row per scenario, the recall over valid candidates, a 95 % bootstrap interval of the
  recall, the recall after look-alike ids are replaced in the invalid candidates, and each
  candidate's assumptions next to the scenario's unsupported requests (ADR-0008 D3, D9, D12);
- `potakt eval rescore <model runs dir> [--corpus DIR] [--dev]` recomputes each run's
  `candidate.txt` and `comparison.json` from its `response.json` alone, sending no request, and
  prints one line per scenario: `unchanged`, `updated (<files>)` or `skipped (no response.json)`
  (exit code 0 all processed, 1 missing directory, a directory not named after a registered model, a
  runs directory that cannot be read, a scenario not in the corpus or a scenario that cannot be
  rescored, whose line is printed while processing continues);
- `potakt eval repairs --model ID [--runs DIR] [--corpus DIR] [--json] [--dev]` reads the model's
  first run and its repair run and prints, for each invalid candidate, what its one repair turn
  gave (valid, invalid, without an answer, not sent, missing) and the recall after one repair
  (ADR-0008 D7), never the gate (exit code 0 printed, 1 missing directory, a first run not
  complete or an unreadable record, 2 usage error, also for an unregistered model id);
- `potakt eval draws [--runs DIR] [--corpus DIR] [--json] [--dev]` reads the three draws of
  `claude-opus-5-5` (`<runs>/claude-opus-5-5`, `<runs>/repeat-2/claude-opus-5-5`,
  `<runs>/repeat-3/claude-opus-5-5`) and prints each draw's micro recall and each scenario's recall
  in the three draws with their mean, minimum and maximum (ADR-0008 D8), never the gate (exit code
  0 printed, 1 missing directory, a draw not complete or an unreadable record, 2 usage error).

There is no agent, solver or server yet; the capabilities below are planned.

## Try it

```
# from the repository root (needs uv: https://docs.astral.sh/uv/)
cd python
uv sync
uv run potakt validate ../examples/clinic-el/model.json
uv run potakt check ../examples/clinic-el/model.json ../examples/clinic-el/solution.json
```

## Planned capabilities

- **Reliable modeling** — conversation + tabular data into a typed, validated, versioned Decision Model;
  the LLM never writes solver code.
- **Ask only what matters** — clarifying questions only when the answer changes the decision.
- **Trust by construction** — every solution re-checked by an independent checker, every constraint
  traceable to its source.
- **Explain and re-plan** — per-constraint score breakdown, "why" answers, counterfactuals and
  minimal-disruption re-optimization.
- **Human control** — approval gates, roles, audit log, cost budget per session.
- **Open and portable** — model-agnostic, solver-agnostic (OR-Tools CP-SAT, Timefold), built on MCP,
  A2A and OpenTelemetry.
- **Measurable** — an evaluation suite with a simulated client and public benchmarks.
- **Extensible** — new domains added as domain packs without touching the core.

## Design

See [`docs/DESIGN.md`](docs/DESIGN.md) and the architecture decision records in [`docs/adr/`](docs/adr/).

## Security

See [SECURITY.md](SECURITY.md) to report a vulnerability privately.

## License

Apache-2.0 — Copyright 2026 Panteleimon Michalakis. See [`LICENSE`](LICENSE).
