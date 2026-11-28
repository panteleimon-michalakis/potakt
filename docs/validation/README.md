# Phase 0 validation corpus

Ten shift-scheduling scenarios (six in Greek) for the Phase 0 experiment (DESIGN §16.1). The
corpus format, the input bundle and the metric are pre-registered in
[ADR-0007](../adr/0007-phase-0-validation-protocol.md); the metric's reference implementation is
`potakt.evaluation`. The Test A harness is pre-registered in ADR-0007 §7; its instruction text is
[`prompts/test-a.md`](prompts/test-a.md), and `potakt eval prompt` shows the exact request.

Before the first run of a model, the owner runs `potakt eval preflight --model <id>` (ADR-0007
§7, amendment of TASK-005c3e): free, read-only calls that check the key and the model (its
metadata and, for Claude, one page of the batch list, and the laptop clock against the API's
`Date` header); no prompt is sent and nothing is recorded, and a check fails only on a definite
contradiction (`preflight failed: <check>: <reason>`, exit code 1).

The owner runs Test A with `potakt eval run`, step by step as described in
[`test-a-runbook.md`](test-a-runbook.md): without `--yes` it prints the plan and the cost upper
bound and sends nothing; with `--yes` it reads the key from `POTAKT_ANTHROPIC_API_KEY` or
`POTAKT_GEMINI_API_KEY`, sends every scenario without a recorded answer (Claude models in one
Message Batch, Gemini one request at a time), records the answers and prints the summary. A
Claude run first compares the laptop clock with the API's (the `Date` header of one free call)
and stops, sending nothing, if they differ by more than two minutes.
`claude-opus-5-5` runs only after `claude-haiku-5-5` has a complete run; the same command again
resumes, after any interruption: a batch whose creation was not confirmed is looked up in the
list of batches before anything is sent, so no batch is paid for twice. A batch whose results
need the reviewer is held (also for a result error that a repeat cannot fix): every run stops
before sending anything until the owner runs `--yes --release <id>` after the reviewer's
decision, which first records what the batch's kept results file holds. Every run checks the
prompt file and the schema section against the SHA256 values pinned in ADR-0008 Appendix A
(which revises ADR-0007 §7), and each
request, when it is built and before anything is sent, against the SHA256 that the harness pins
for that scenario and model (the dry run too); no run sends a scenario whose earlier answer
could not be saved (`response.json.tmp`, never committed). Before the first batch of a Claude
model, a run waits until two minutes after it started and stops, sending nothing, if the
workspace has a batch that is not cancelled, is in no `batches.json` and is not in
`runs/test-a/acknowledged-batches.txt` (written only on the reviewer's decision, with the command
in the runbook, and committed with the records). Only one `--yes` run at a time: it holds the
lock file `runs/test-a/.eval-run.lock` (never committed). After a Claude run that made an API
call other than the clock check and was not interrupted, it runs a check for unrecorded batches
after the run: up to five minutes after the last batch creation it lists the batches again and
names each one that no run recorded and the reviewer has not acknowledged (a paid duplicate the
reviewer decides about; only a batch still in progress can be cancelled); this never changes the
records or the exit code. A Claude scenario without an answer after four batches is sent once
more at least 24 hours after the fourth (until then every run stops before sending anything and
names that time); after a fifth batch without an answer it counts as an invalid candidate
(ADR-0008 D6); a Gemini scenario is sent again by every run until it has an answer. After a
model's first run is complete, `potakt eval run --model <id> --repair` sends one repair request
per invalid candidate whose answer holds text (ADR-0008 D7), and
`potakt eval run --model claude-opus-5-5 --repeat K` (K = 2, then 3) sends the pinned first
requests again (ADR-0008 D8), each with the files, lock and checks of a first run. Exit code 0:
all recorded or the plan printed; 1: the run stopped (the reason on stderr), a held batch, a
missing or invalid key, the order refused, another run active, a `--release` of a batch that is
not held, an unknown batch in the workspace, a request that differs from its pin, a corpus `--yes`
run before the freeze, a scenario or runs directory of the other set (`--dev`, see below), a
missing directory, a corpus without a scenario, an unexpected error (its type only, never its
text) or an interruption; 2: usage error, also for an unregistered model id, `--release` without
`--yes`, `--repeat` for another model than `claude-opus-5-5`, or `--repair` with `--repeat`.

Test A records go to `runs/test-a/<model>/<scenario id>/` (ADR-0007 §7 and its amendment):
`request.json`, `response.json` (the raw answer, written first and never overwritten; UTF-8, or
ASCII with every non-ASCII character escaped if any string in the answer holds an unpaired
surrogate, which has no UTF-8 form; the answer is malformed only when its text or its stop holds
one), `candidate.txt` and `comparison.json`; a Gemini run also writes `received.json`
(`{"received_at": "<UTC, whole seconds>"}`, read when the answer arrived) just before
`response.json` (ADR-0008 D5). For a Claude model, `runs/test-a/<model>/` also holds `batches.json`
(one entry per batch creation: the batch id, the scenarios, when the create request was sent, the
batch's creation time, the state `creating`, `open`, `held`, `done` or `failed`, the problems that
held the batch, kept after its release, and `ended_at`: for an ended batch the time the API
reported, else `null`; ADR-0008 D5) and `batch-<id>.results.jsonl` (the raw batch results); the
summary and `eval rescore` ignore these files. `candidate.txt` and `comparison.json` are derived
from `response.json` alone, so `uv run potakt eval rescore ../docs/validation/runs/test-a/<model>`
recomputes them offline after a harness fix, without a new request; it prints `unchanged`,
`updated (<files>)` or `skipped (no response.json)` per scenario and exits 1 for a missing
directory, a directory not named after a registered model, a runs directory that cannot be read, a
scenario not in the corpus or a scenario that cannot be rescored; its line says so and processing
continues. `potakt eval summary` reports a model's results; the Test A gate is read only from a
complete summary of `claude-opus-5-5`. The summary's cost counts every answer's tokens at the pinned
prices. A refusal outside the billed categories is not billed, so the summary may overstate the
cost. Its per-scenario rows, the recall over valid candidates, the bootstrap interval (ADR-0008 D3)
and the recall after look-alike ids (ADR-0008 D9) never change the gate; the owner rates the lines
under «Unsupported requests and assumptions» (ADR-0008 D12).

Repair runs record under `runs/test-a/repair/<model>/<scenario id>/` and the two repeats of
`claude-opus-5-5` under `runs/test-a/repeat-<k>/claude-opus-5-5/<scenario id>/` (k = 2, 3), with
the same files as a first run and their own `batches.json`; the one lock
`runs/test-a/.eval-run.lock` and the one `runs/test-a/acknowledged-batches.txt` cover every run,
and the batch checks read every `batches.json` of these directories. A scenario given up after
its fifth batch (ADR-0008 D6) has `comparison.json` (an invalid candidate whose one issue is
`no answer after 5 batches (ADR-0008 D6)`) and `unanswered.json`
(`{"batches": [<the five batch ids>]}`), and no `response.json`: the summary counts it with the
stop `no-answer`, `eval rescore` skips it, and it is never sent again. `potakt eval repairs
--model <id>` reports the recall after one repair from the first run and the repair run (exit
code 0 printed, 1 missing directory, a first run not complete or an unreadable record, 2 usage
error, also for an unregistered model id), and `potakt eval draws` each scenario's recall in the
three draws of `claude-opus-5-5` with their mean, minimum and maximum (exit code 0 printed, 1
missing directory, a draw not complete or an unreadable record, 2 usage error); both are offline.
None of the repair or repeat runs and neither report changes the gate.

The development set (ADR-0008 D1 and its amendment) is `dev/`: three scenarios in the corpus
format (`91-swimming-pool`, `92-museum-front-desk`, `93-fuel-station`) that never count for a
gate. The per-scenario tests of `python/tests/test_validation_corpus.py` check them too; the
composition tests do not. `potakt eval run --dev` sends only them, checks each request against
the development pins (ADR-0008 Appendix A) and records under `runs/dev/round-1/`, with its own
lock and acknowledged batches; the owner runs it in the workspace `potakt-dev`, as
[`dev-runbook.md`](dev-runbook.md) describes. Without `--dev`, a run refuses a development
scenario and any runs directory under `runs/dev/`; with `--dev`, it refuses a corpus scenario
and any runs directory under `runs/test-a/`. Until the commit tagged `phase0-freeze`,
`potakt eval run --yes` without `--dev` stops before sending anything, so no corpus scenario is
sent before the freeze; its dry run still prints the plan. `--dev` also sets the defaults of
`eval summary`, `eval rescore`, `eval repairs` and `eval draws` to the development set.

Each scenario is one directory, `scenarios/<NN>-<slug>/`:
- `request.md`: the manager's message, the only free text the LLM sees;
- the CSV files named in the request;
- `truth.json`: the ground-truth Decision Model (DM 0.2);
- `solution.json`: a reference solution with hard score 0 under the truth;
- `scenario.json`: metadata (reference score, disruption, unsupported requests, tags, notes).

To check a scenario, from `python/`:
`uv run potakt validate ../docs/validation/scenarios/<dir>/truth.json` and
`uv run potakt check ../docs/validation/scenarios/<dir>/truth.json ../docs/validation/scenarios/<dir>/solution.json`.
The corpus tests in `python/tests/test_validation_corpus.py` check every ADR-0007 rule for all
scenarios (`uv run pytest tests/test_validation_corpus.py`).

The corpus is frozen by the commit tagged `phase0-freeze`, before its first LLM run: any later
change needs a new ADR (ADR-0007 §1, ADR-0008 D1).

All scenarios are fictional: every person, document number and plan is invented; organisations, places and public facts appear only for realism, with sources in each `scenario.json` → `notes`.
