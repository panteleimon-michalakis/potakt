# ADR-0008: Phase 0 protocol revision before the first LLM run

- **Status:** Accepted
- **Date:** 2026-11-09

## Context

TASK-005r1 reviewed the whole project before the first paid run; no model had seen any prompt. It
found that the experiment of ADR-0007 could still decide Gate 1 for reasons other than the one it
measures: the schema section did not show many rules that make a Decision Model invalid, Test B's
baseline was not fixed, one invalid answer can move the gate number by up to 15 points, and two
truth rules miss encodings with the same effect. ADR-0007 already carries six amendments; this ADR
records the revision in one place. Where it changes ADR-0007, it says so, and ADR-0007 points here.

## Decision

### D1. Development set, freeze, and "before any LLM run"
- Development scenarios live in `docs/validation/dev/`, in the corpus format of ADR-0007 §2, and
  never count for a gate. Before the freeze, models run on them only: to test the harness end to end
  and to revise the instruction, the schema text and the settings. Their records are committed under
  `docs/validation/runs/dev/`, and the report lists every revision they caused.
- No corpus scenario is sent to any model before the freeze. "Before the first LLM run" and "before
  any LLM run" in ADR-0007 mean before the first run on a corpus scenario.
- The freeze is the commit tagged `phase0-freeze`, an annotated tag pushed to GitHub before the
  first corpus run. It fixes the corpus, the instruction texts, the schema section, the payload
  pins, the Test B and judge prompts, and every rule of ADR-0007, this ADR and ADR-0009. After it no
  request byte changes; between the `claude-haiku-5-5` and the `claude-opus-5-5` corpus runs only
  changes that leave every request byte unchanged are allowed (a fix found by `eval rescore`, a
  runbook fix). Any other later change needs a new ADR, and the results are reported under both the
  old and the new rule (ADR-0007 §1).

**Amendment (2026-11-27, TASK-005e6, before any LLM run).** The development set is
`91-swimming-pool`, `92-museum-front-desk` and `93-fuel-station` in `docs/validation/dev/`,
written by the reviewer; the per-scenario corpus tests check them, the composition tests do not.
`potakt eval run --dev` sends only them, checks each request against `DEV_PAYLOAD_SHA256`
(Appendix A) and records under `docs/validation/runs/dev/round-1/`; a later round, after a
revision, records in a directory of its own. A run without `--dev` refuses a development scenario
and any runs directory under `docs/validation/runs/dev/`; a run with `--dev` refuses a corpus
scenario and any runs directory under `docs/validation/runs/test-a/`. While `CORPUS_FROZEN` in
`python/src/potakt/evaluation/runner.py` is `False`, `potakt eval run --yes` without `--dev` stops
before anything is sent; the commit tagged `phase0-freeze` sets it to `True`, and no other commit
changes it.

### D2. The schema section shows every validation rule
- The schema section (ADR-0007 §3 and §7 «Prompt») states every rule that `potakt validate`
  enforces on a Decision Model and on its bindings to the data: by a JSON Schema draft 2020-12
  keyword where one expresses the rule exactly, by a description otherwise. An inventory test maps
  every validation message in the code to the place where the schema shows its rule. The set of
  valid Decision Models does not change, with one exception: a horizon date written as a
  Unix-timestamp string (for example "1794787200"), which the parser accepted by accident and
  ADR-0004 never allowed, is now rejected. A differential test checks, both ways, that the schema
  and the validator disagree only on rules a description states.
- The instruction asks for a model that "conforms to the schema and to the rules its descriptions
  state", and to "bind the data files you need by their file names exactly as given (no folder)".
- The pins in force are listed in Appendix A; every change before the freeze updates them.

**Amendment (2026-11-28, TASK-005e8, before any LLM run).** Ids in scope conditions are references.
In a condition on `id` with any `op` but `gte` and `lte`, every value must be an id of the data: a
resource id in resource conditions, a task id in task conditions. Any other value, also one that is
not a string, makes the model invalid at data level (ADR-0004 «Validation»), with the message
`unknown resource id '<value>' in a scope condition` (or `task`) and, when exactly one data id is
its look-alike, the hint of D9; D9's replacement and D7's repair cover these values as they cover
every unknown id. Until now such a condition selected nothing with `eq` and everything with `ne`,
and the schema section said so: a model that wrote a data id with a Latin look-alike letter (`K2`
for `Κ2`) got a valid model whose rule applied to nobody, without any message. Nine of the ten
corpus truths and all three development truths scope rules by id; in 02, 05, 06 and 93 those ids
hold Greek capitals that have Latin look-alikes. Such a candidate now counts as invalid instead of
losing only its scoped rules; the recall after look-alike ids (D9) and the repair turn (D7) report
how much of that is the letter alone. With `gte` and `lte` the value is a bound, not a reference,
and stays free. Rejected alternative: checking the values of conditions on other attributes against
the data, because a request may name a value that no resource or task of this horizon has (a skill
nobody holds this week), and the model must still be able to state that rule. This is the second
exception to D2's «the set of valid Decision Models does not change»; the Decision Model version
does not change. The schema section's SHA256 and every payload pin change (Appendix A).

### D3. The gate number and its uncertainty (Test A)
The summary of ADR-0007 §5.4 also shows, without changing the gate:
- (a) one row per scenario: language, difficulty, truth count, validity, stop reason, output and
  thinking tokens, estimated cost, matched count, recall and precision and, for an invalid
  candidate, the class of its first issue (JSON or fence, schema, cross-field rule, data file,
  data-level id or attribute, stop reason);
- (b) the micro recall over the valid candidates only, labelled "not the gate";
- (c) a 95 % percentile bootstrap interval of the micro recall: the scenarios are resampled with
  replacement 10 000 times with the seed 20261109, and Σ matched / Σ truth is computed in each
  resample.

A result whose interval contains 0.70 is decided by its point value like any other, and the report
says that it lies within the uncertainty of a ten-scenario corpus. No decision band is added.

**Amendment (2026-11-13, TASK-005e3, before any LLM run).** How the summary computes (a) and (c).
The thinking tokens of (a) are Anthropic's `usage.output_tokens_details.thinking_tokens` and
Gemini's `usageMetadata.thoughtsTokenCount` (0 when absent); they are part of the output tokens,
and the summary names every run whose response does not report them. A row's estimated cost is
that run's tokens at the pinned prices. In (c) the scenarios are the scored ones, in the order of
the rows; a draw is `int(r.random() * n)` with `r = random.Random(20261109)`, the one part of
Python's `random` whose sequence its documentation keeps the same across versions; the interval
is the nearest-rank 2.5th and 97.5th percentiles, the 250th and the 9 750th of the 10 000 sorted
values; no interval is computed if a scored scenario has no truth constraint.

### D4. Output budget
`max_tokens` stays 64000 (ADR-0007 §7, amendment of 2026-11-07), unless a development run of
`claude-opus-5-5` stops with `max_tokens` or uses more than 48 000 output tokens. In that case the
output budget is decided again by an amendment to this ADR before the freeze, with new pins.

### D5. Records
`batches.json` also keeps each ended batch's `ended_at` as the API reports it. A Gemini run writes
`received.json` (`{"received_at": <UTC instant>}`) next to `response.json`. Neither changes a score.

**Amendment (2026-11-25, TASK-005e4, before any LLM run).** Every `batches.json` entry has the key
`ended_at`. On a `held` or `done` entry it holds the `ended_at` of the batch object whose poll first
showed the batch ended, exactly as sent, when that is an RFC 3339 instant; it is `null` on every
other entry and when the API gave none or an odd value, which never stops a run. `received_at` is
the laptop's UTC clock read once the `200` answer arrived, in whole seconds (`2026-12-01T10:15:03Z`,
the form of `started_at`). `received.json` is written just before `response.json`, so every
recorded Gemini answer has one, and the next attempt replaces the file of an attempt that was not
recorded. Claude runs write none.

**Amendment (2026-11-27, TASK-005e5, before any LLM run).** If `received.json` cannot be written,
the answer is not recorded and the run stops; the next run sends that scenario again. Whether the
file can be written does not depend on the answer, so the answer that is kept is not chosen by its
content.

### D6. A scenario that never gets an answer
A corpus scenario that has no answer after four batches is sent again in one more run, at least 24
hours later. If it still has no answer, it counts as an invalid candidate for the gate (every truth
constraint of that scenario missed), and the report says so.

**Amendment (2026-11-27, TASK-005e5, before any LLM run).** D6 applies to the Claude models, which
send through the Message Batches API; a Gemini scenario without an answer is sent again by every
run until it has one, and the report names it. A scenario counts as sent in a batch when an entry
of `batches.json` in state `open`, `held` or `done` lists it. After its fourth batch without an
answer, the run stops before sending anything until 24 hours after the `started_at` of that fourth
batch, and names that time; then the scenario goes into one more batch with any other pending
scenario. After its fifth batch without an answer it is not sent again: the run writes its
`comparison.json` as an invalid candidate whose one issue is `no answer after 5 batches (ADR-0008
D6)`, then `unanswered.json` (`{"batches": [<the five batch ids>]}`), and no `response.json`. The
summary counts it as an invalid candidate with the stop `no-answer` and says so in a note. The same
holds in the repair and repeat runs.

### D7. One repair turn, reported apart
After a model's corpus run is complete, each invalid candidate gets one repair request. It is the
same request plus the answer as the assistant turn and one user message: `The Decision Model is not
valid:`, then one issue per line (`<path>: <message>`), then `Answer with the corrected JSON object
only.` The repaired candidate is scored like the first and reported as "recall after one repair". It
never decides the gate.

**Amendment (2026-11-27, TASK-005e5, before any LLM run).** `potakt eval run --model <model>
--repair` runs only after that model's first run is complete, and records under
`docs/validation/runs/test-a/repair/<model>/` with the files, lock, batch rules and checks of a
first run. A candidate gets a repair request when its first comparison is invalid and the text of
its answer (the text that `candidate.txt` is extracted from) holds a character that is not white
space; one with no answer or an empty answer is not sent and stays unrepaired. The request is the
first request, after its pin is checked, with two turns appended: the assistant turn (`model` for
Gemini) holding that answer text exactly, without thinking blocks or thought signatures, and a user
turn: `The Decision Model is not valid:`, the issues of the first `comparison.json` in their order,
one `<path>: <message>` per line (a line break inside one becomes a space), and `Answer with the
corrected JSON object only.`, joined by line feeds. The repaired answer is scored like a first
answer. `potakt eval repairs` gives the recall after one repair: the matched count of each candidate
that the repair made valid replaces the 0 of its first candidate.

### D8. Draw-to-draw variation
After the first `claude-opus-5-5` corpus run is complete, the same ten requests are sent twice more
and recorded under `docs/validation/runs/test-a-repeats/claude-opus-5-5/<k>/` (k = 2, 3). The report
gives each scenario's recall over the three draws (mean, minimum and maximum) and the three micro
recalls. These runs never change the gate or a first-attempt record.

**Amendment (2026-11-27, TASK-005e5, before any LLM run).** The repeats are recorded under
`docs/validation/runs/test-a/repeat-<k>/claude-opus-5-5/` (k = 2, 3) instead of
`docs/validation/runs/test-a-repeats/`, so that one lock, one `acknowledged-batches.txt` and the
batch checks of ADR-0007 §7 cover them. `potakt eval run --model claude-opus-5-5 --repeat <k>`
sends the pinned first requests again; repeat 2 runs only after the first `claude-opus-5-5` run is
complete, and repeat 3 only after repeat 2 is. Once the three draws are complete, `potakt eval
draws` gives each scenario's recall in each draw with their arithmetic mean, minimum and maximum,
and each draw's micro recall.

### D9. Look-alike ids
Ids are compared exactly. Two ids are look-alikes when they become equal after every Greek capital
letter that has a Latin look-alike (Α Β Ε Ζ Η Ι Κ Μ Ν Ο Ρ Τ Υ Χ) is replaced by that Latin letter
(A B E Z H I K M N O P T Y X).
- A validation message about an unknown id names the one data id that is its look-alike, if exactly
  one is.
- The report also gives, without changing the gate, the recall after every unknown id in each
  invalid candidate is replaced by its unique look-alike data id, and the number of candidates this
  makes valid.

**Amendment (2026-11-25, TASK-005e4, before any LLM run).** How the summary computes the second
point. Only a candidate whose first failing stage is data-level validation can change: every issue
of that stage that names an unknown resource or task id, at a JSON pointer that leads to a string
the candidate wrote, has that string replaced by the one data id of the same kind that is its
look-alike, if exactly one is. The data ids are those of the candidate's own bindings of the
scenario's files; an id read from a data file is never replaced. The changed candidate is
evaluated like a first answer; if it is valid, its matched count replaces the 0 of the invalid
candidate in the recall. The summary line `Recall after look-alike ids (not the gate)` names the
candidates this makes valid.

### D10. Equal effect under the truth's hard pair rules (ADR-0007 §5.2)
Let F be the set of (resource, task) pairs that the truth's hard `requires_attribute` and
`unavailable` rules forbid on the truth's data (`forbidden_pairs`). Before matching, in both the
truth and the candidate:
- a `stability` baseline loses its pairs in F;
- a `together` rule's in-scope tasks lose the tasks that F forbids to both of its resources;
- an `apart` rule's in-scope tasks lose the tasks that F forbids to at least one of its resources.

On every plan that keeps the truth's hard pair rules, these differences change no `together` penalty
and no `apart` violation. They shift every plan's `stability` penalty by the same amount, so they
rank those plans identically. The rule applies to the primary and to the merged recall (ADR-0007
§5.3 and §5.7).

### D11. Diagnostics (ADR-0007 §5.5)
A new informational category, `other_template_same_effect`, covers an unmatched truth constraint
whose hardness and set of penalized or forbidden (resource, task) pairs on the plan "every resource
works every task", computed with the checker, equal those of an unmatched candidate constraint of
another template. It never changes recall or the gate.

### D12. Flagged unsupported requests (ADR-0007 §5.6)
The summary prints each candidate's assumption texts next to the scenario's `unsupported` quotes. An
assumption flags an unsupported request if a reader of the scenario language finds in it the
request's subject: the people, the attribute and the time it names. The owner rates, the reviewer
checks, and the count is reported per model.

### D13. Budget
The Phase 0 API budget is a hard cap of US$70, enforced by the Anthropic workspace spend limit and
raised in stages so that each stage covers the worst case of every run before it: $15 for the
development runs, $50 before the corpus Test A runs and $70 before Test B. The upper bounds are
about $15 for the development runs, about $31 for Test A (first attempt $7.63, two repeats $15.26,
plus repairs and Haiku) and about $13 for Test B with its judge. This replaces DESIGN §16.1's
"≈ €5", and the actual costs are reported. DESIGN's development budget target for later phases
(≤ €20/month) is unchanged.

**Amendment (2026-11-27, TASK-005e6, before any LLM run).** The development runs use a workspace
of their own, `potakt-dev`, with a monthly spend limit of $15, so that their batches never appear
in the batch checks of the corpus runs; it is archived when the reviewer closes the development
runs (archiving deactivates its keys and keeps its history). `potakt-phase0` serves only the corpus
runs: its limit is $50 before the Test A runs and $55 before Test B, so the two limits together
stay within the $70 cap. A batch may go slightly over a workspace's limit, and the limits are
monthly, so before each stage the owner also adds up the cost of every month and workspace on the
Console's Cost page; the report gives the totals.

### D14. Test B
ADR-0009 fixes the full protocol before the freeze. This ADR fixes:
- **Baseline:** `claude-opus-5-5` through the Message Batches API, with only the code execution tool
  (`code_execution_20260521`, no web access), effort `high`, no sampling parameters.
- **Messages:** the first message is a pinned instruction plus the bundle of ADR-0007 §3 without the
  schema. The second message is the disruption of ADR-0007 §6, in the scenario language, in the same
  container.
- **Plan and attempts:** the plan is the last `json` code block of the answer; one first attempt per
  scenario and turn. (V) is reported split into "no plan or invalid plan" and "hard violation".
- **Rubric:** the owner and one LLM judge of another model family rate it. The judge is pinned and
  checked against the owner's ratings on the development set. The verdict is "no" only if both say
  "no"; the raw agreement and Cohen's κ are reported.
- **Minimal count:** computed with OR-Tools CP-SAT, pinned in `uv.lock`, in at most 600 s per
  scenario; a value not proven optimal is flagged.

### D15. Schedule
Gate 1 is decided after the frozen runs, not at the "end of week 2" of DESIGN §16.2. The report
gives the dates.

## Consequences
- Every analysis rule exists before any corpus result. The development runs absorb harness and
  wording problems that would otherwise surface first on the test set.
- More engineering before Gate 1: development scenarios and runs, the reporting code, the repair and
  repeat runs, and the Test B harness. The cost cap rises from about €5 to US$70.
- The metric stays strict on meaning and lenient only on encodings whose effect is provably equal
  (D10). Other equal-effect encodings are reported (D11). A plan-level check, solving each candidate
  and scoring the plan under the truth, is left to Phase 1.

## Appendix A — pins in force
- Instruction `docs/validation/prompts/test-a.md`: SHA256 `2dcb497384a35ae227ccc8df46349d6179162687093ac16e0cd48be9f406263c`.
- Schema section (`potakt schema`): SHA256 `891d214992aeaaf11f0693bc643bb1dea5d10038ce486efd4aba1f9ddc794a04`.
- Payloads: the 30 values of `PAYLOAD_SHA256` in `python/src/potakt/evaluation/runner.py` at the
  commit that last changed this appendix.
- Development payloads: the 9 values of `DEV_PAYLOAD_SHA256` in
  `python/src/potakt/evaluation/runner.py` at the commit that last changed this appendix (the
  development set of D1: three scenarios for each of the three models).
