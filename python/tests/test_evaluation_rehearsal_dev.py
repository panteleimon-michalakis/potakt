"""TASK-005e7 decision 1: a rehearsal of the development runbook, end to end, through the CLI.

One test follows ``docs/validation/dev-runbook.md`` §1-§7 in its order, command by command: each
command is a line the runbook writes (or its "the same for" variant), invoked through
``CliRunner`` without ``uv run potakt``, with ``--dev`` and without ``--corpus`` or ``--runs``.
It runs before the freeze: no fixture sets ``CORPUS_FROZEN``, and the test asserts that it is
``False`` at its start and at its end, so a run without ``--dev`` is refused first.

The scenarios are the repository's development set (``DEV_CORPUS_PATH``, read only, no copy), so
the rehearsal proves the real development files. The defaults of the runs directories are moved
under ``tmp_path`` (``cli.DEV_RUNS_PATH``, ``runner_module.DEV_RUNS_ROOT``, ``RUNS_PATH`` of both
modules), so the test writes only under ``tmp_path``; the repository's ``docs/validation/runs`` is
checked unchanged. Fake keys, a fake clock with recorded sleeps and one router transport stand in
for the outside world: the Models API of both providers (the preflights, with the answers of
``test_cli_eval_preflight.py``), the Message Batches fake and the Gemini fake.

The answers: Haiku 91 the truth, 92 a schema error (``schema_version`` "0.1"), 93 the truth with
every staff id written with the Latin K instead of the Greek capital Kappa (ADR-0008 D9); Gemini 91
and 92 the truth, 93 prose; Opus 91 and 92 the truth, 93 cut by the output budget (ADR-0008 D4);
every repair and repeat answers the truth. At the end, the runs directory holds exactly the
expected files, the fake keys are in no file and no output, every request is the pinned one and
every batch is recorded.
"""

import email.utils
import hashlib
import json
import re
from pathlib import Path
from typing import Any

import pytest
from runner_helpers import KEY, Sleeps, anthropic_message, files_containing, gemini_response
from test_cli_eval_preflight import claude_model, gemini_model, list_page, ok
from test_evaluation_rehearsal import GEMINI_KEY, Router
from test_evaluation_rehearsal_repairs import expected_repair, prompt_bytes
from test_evaluation_runner_anthropic import FakeBatches
from test_evaluation_runner_gemini import FakeGemini
from typer.testing import CliRunner, Result

import potakt.cli as cli
import potakt.evaluation.runner as runner_module
from potakt.cli import app
from potakt.evaluation import DEV_CORPUS_PATH
from potakt.evaluation.runner import (
    DEV_PAYLOAD_SHA256,
    GEMINI_COST_LINE,
    GEMINI_MODEL_URL,
    MODELS_URL,
    NOT_FROZEN,
    PREFLIGHT_PASSED,
    RUNS_PATH,
)
from potakt.evaluation.transport import HttpResponse

HAIKU = "claude-haiku-5-5"
OPUS = "claude-opus-5-5"
GEMINI = "gemini-3.8-flash"
POOL, MUSEUM, FUEL = "91-swimming-pool", "92-museum-front-desk", "93-fuel-station"
DEV = (POOL, MUSEUM, FUEL)
TRUTHS = {POOL: 6, MUSEUM: 8, FUEL: 9}  # the truth counts of the development set, 23 in all
KAPPA = "\N{GREEK CAPITAL LETTER KAPPA}"
REPOSITORY = Path(__file__).resolve().parents[2]
DEV_RUNBOOK = REPOSITORY / "docs" / "validation" / "dev-runbook.md"
# The repository's runs directory, as the runner resolves it (bound at import, before any patch).
REPOSITORY_RUNS = RUNS_PATH.parent
RUNBOOK_RUNS = "../docs/validation/runs/dev/round-1/"  # the runbook's paths, from python/
RUN_FILES = ("request.json", "response.json", "candidate.txt", "comparison.json")
WORKSPACE_WAIT = "waiting 120 s before checking the workspace for batches that no run recorded"
AUDIT_WAIT = re.compile(r"waiting \d+ s before checking for batches that no run recorded\n")
PROSE = "I would put Nikos on the till on Monday morning and Rena on the pumps."
TRUNCATED = 1500  # characters of 93's fenced truth that Opus writes before the output budget


def truth(name: str) -> str:
    return (DEV_CORPUS_PATH / name / "truth.json").read_text(encoding="utf-8")


def fenced(text: str) -> str:
    """An answer text as a model writes one: a single ```json fence."""
    return "```json\n" + text.rstrip("\n") + "\n```"


def schema_error() -> str:
    """Haiku's 92: the truth with ``schema_version`` "0.1", one schema issue."""
    document = json.loads(truth(MUSEUM))
    document["schema_version"] = "0.1"
    return json.dumps(document, ensure_ascii=False, indent=2)


def latin(node: object) -> object:
    """``node`` with every staff id (the Greek capital Kappa, then digits) in the Latin K."""
    if isinstance(node, str):
        return "K" + node[1:] if re.fullmatch(KAPPA + r"\d+", node) else node
    if isinstance(node, list):
        return [latin(item) for item in node]
    if isinstance(node, dict):
        return {key: latin(value) for key, value in node.items()}
    return node


def look_alike() -> str:
    """Haiku's 93: the truth with every staff id written with the Latin K (ADR-0008 D9)."""
    return json.dumps(latin(json.loads(truth(FUEL))), ensure_ascii=False, indent=2)


def succeeded(model: str, text: str) -> dict[str, Any]:
    return {"type": "succeeded", "message": anthropic_message(model, fenced(text))}


def cut_off() -> dict[str, Any]:
    """Opus's 93: stopped by the output budget, 64000 output tokens, a truncated text."""
    message = anthropic_message(OPUS, fenced(truth(FUEL))[:TRUNCATED], "max_tokens")
    message["usage"] = {"input_tokens": 1000, "output_tokens": 64000}
    return {"type": "succeeded", "message": message}


def claude_outcome(number: int, scenario: str) -> dict[str, Any]:
    """Batch 1 is Haiku's first run, 2 Opus's, 3 and 4 the repairs of Haiku and Opus, 5 and 6
    Opus's repeats: every answer is the truth, except the first runs' 92 and 93."""
    if number == 1 and scenario != POOL:
        return succeeded(HAIKU, schema_error() if scenario == MUSEUM else look_alike())
    if number == 2 and scenario == FUEL:
        return cut_off()
    return succeeded(HAIKU if number in (1, 3) else OPUS, truth(scenario))


class DevGemini(FakeGemini):
    """``FakeGemini`` over the development set: a request's scenario is the one whose
    ``request.md`` its first user message contains."""

    @staticmethod
    def scenario_of(body: bytes) -> str:
        text = json.loads(body)["contents"][0]["parts"][0]["text"]
        requests = {
            name: (DEV_CORPUS_PATH / name / "request.md").read_text(encoding="utf-8").strip()
            for name in DEV
        }
        return next(name for name, request in requests.items() if request in text)


class DevRouter(Router):
    """``Router`` plus the free Models API calls of ``eval preflight`` (both providers), answered
    with the fake documents of ``test_cli_eval_preflight.py``; each carries only its own key."""

    def send(
        self, method: str, url: str, headers: dict[str, str], body: bytes | None, timeout: float
    ) -> HttpResponse:
        if url.startswith(f"{MODELS_URL}/"):
            assert (method, body) == ("GET", None)
            assert headers["authorization"] == f"Bearer {KEY}"
            assert "x-api-key" not in headers and "x-goog-api-key" not in headers
            answer = ok(claude_model(url.removeprefix(f"{MODELS_URL}/")))
            # TASK-005c3g G2: the API's clock in a Date header, as the batch fake sends it.
            moment = self.batches.now().replace(microsecond=0)
            date = email.utils.format_datetime(moment, usegmt=True)
            return HttpResponse(answer.status, {**answer.headers, "date": date}, answer.body)
        if url == GEMINI_MODEL_URL.format(model=GEMINI):
            assert (method, body) == ("GET", None)
            assert headers["x-goog-api-key"] == GEMINI_KEY
            assert "authorization" not in headers and "x-api-key" not in headers
            return ok(gemini_model())
        return super().send(method, url, headers, body, timeout)


def runs_snapshot() -> list[tuple[str, str]] | None:
    """Every file under the repository's ``docs/validation/runs`` with the SHA256 of its bytes;
    ``None`` if it does not exist (as ``test_cli_process.py`` does for ``RUNS_PATH``)."""
    if not REPOSITORY_RUNS.exists():
        return None
    return sorted(
        (
            path.relative_to(REPOSITORY_RUNS).as_posix(),
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in REPOSITORY_RUNS.rglob("*")
        if path.is_file()
    )


def runbook_commands() -> list[str]:
    """Every ``uv run potakt`` command that the development runbook writes, in a code block or
    in backticks, in the order of its first occurrence."""
    text = DEV_RUNBOOK.read_text(encoding="utf-8")
    found = [match.strip() for match in re.findall(r"uv run potakt [^`\n]+", text)]
    return list(dict.fromkeys(found))


def closing_summary(result: Result, model: str) -> str:
    """The summary that closes a ``--yes`` run: its stdout from the summary's first line."""
    return result.stdout[result.stdout.index(f"Test A summary: {model}\n") :]


def repair_cost(runs: Path, model: str, names: list[str]) -> float:
    """The repair run's cost upper bound, as the repairs rehearsal computes it: the UTF-8 bytes of
    the system text and of every message of each repair request as input tokens, max_tokens as
    output tokens, at the batch prices pinned on 2026-11-02."""
    price_in, price_out = {HAIKU: (0.05, 0.25), OPUS: (2.0, 10.0)}[model]
    size = 0
    for name in names:
        first = prompt_bytes(DEV_CORPUS_PATH, name, model)
        payload = json.loads(expected_repair(runs, model, name, first))
        size += len(payload["system"].encode("utf-8"))
        size += sum(len(turn["content"].encode("utf-8")) for turn in payload["messages"])
    return (size * price_in + len(names) * 64000 * price_out) / 1e6


def repairs_text(model: str, classes: dict[str, str]) -> str:
    """The ``eval repairs`` report of ``model`` whose invalid first candidates (``classes``: each
    one's first issue class) all came back valid after one repair."""
    invalid = list(classes)
    matched = sum(count for name, count in TRUTHS.items() if name not in classes)
    lines = [
        f"Repairs: {model} (ADR-0008 D7, not the gate)",
        f"First run: 3 scored, {3 - len(invalid)} valid, {len(invalid)} invalid",
        f"Repair run: {len(invalid)} recorded, 0 without an answer, 0 not sent, 0 missing",
        "Complete: yes",
        f"Recall: {matched / 23:.3f} ({matched}/23)",
        f"Recall after one repair (not the gate): 1.000 (23/23); {len(invalid)} of {len(invalid)} "
        f"invalid candidates valid after one repair ({', '.join(invalid)})",
        "Per invalid candidate:",
        *(
            f"  {name}: first invalid ({classes[name]}), repair valid, matched {TRUTHS[name]} of "
            f"{TRUTHS[name]}"
            for name in invalid
        ),
    ]
    return "\n".join(lines) + "\n"


def test_the_development_runbook_end_to_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner_module.CORPUS_FROZEN is False  # before the freeze: no fixture changes it
    assert sorted(path.name for path in DEV_CORPUS_PATH.iterdir()) == list(DEV)
    repository_runs = runs_snapshot()
    commands = runbook_commands()
    runs_root = tmp_path / "runs"
    monkeypatch.setattr(cli, "DEV_RUNS_PATH", runs_root / "dev" / "round-1")
    monkeypatch.setattr(runner_module, "DEV_RUNS_ROOT", runs_root / "dev")
    monkeypatch.setattr(runner_module, "RUNS_PATH", runs_root / "test-a")
    monkeypatch.setattr(cli, "RUNS_PATH", runs_root / "test-a")
    dev_runs = cli.DEV_RUNS_PATH
    clock = Sleeps()
    batches = FakeBatches(outcome=claude_outcome, clock=clock, stamp_with_clock=True)
    gemini = DevGemini()
    router = DevRouter(batches, gemini)
    monkeypatch.setattr(cli, "make_transport", lambda: router)
    monkeypatch.setattr(cli.time, "sleep", clock)
    monkeypatch.setattr(cli, "utc_now", clock.now)
    results: list[Result] = []
    quoted: list[str] = []  # each command as the runbook writes it
    written: list[str] = []  # each command as run, after the "the same for" replacements

    def potakt(*args: str | Path) -> Result:
        result = CliRunner().invoke(app, [str(arg) for arg in args])
        results.append(result)
        return result

    def step(line: str, *same_for: tuple[str, str]) -> Result:
        """Run ``line``, a command the runbook writes, after the replacements of a "the same
        for" sentence; a runbook path becomes the same path under ``cli.DEV_RUNS_PATH``."""
        assert line in commands, line
        quoted.append(line)
        for old, new in same_for:
            line = line.replace(old, new)
        written.append(line)
        args: list[str | Path] = [
            dev_runs / arg.removeprefix(RUNBOOK_RUNS) if arg.startswith(RUNBOOK_RUNS) else arg
            for arg in line.removeprefix("uv run potakt ").split()
        ]
        return potakt(*args)

    def audited(result: Result, lists_before: int) -> None:
        """TASK-005c3d H13: a Claude ``--yes`` run lists the workspace once before its first
        batch (TASK-005c3h H6), then the audit lists once more and names no batch."""
        assert batches.lists - lists_before == 2, result.output
        assert AUDIT_WAIT.search(result.stdout), result.stdout
        assert "warning" not in result.output

    # 0. Before the freeze, a run without --dev sends nothing; with --dev, no key is set yet.
    refused = potakt("eval", "run", "--model", HAIKU, "--yes")
    assert (refused.exit_code, refused.stdout, refused.stderr) == (1, "", f"{NOT_FROZEN}\n")
    no_key = potakt("eval", "run", "--model", HAIKU, "--dev", "--yes")
    assert (no_key.exit_code, no_key.stdout) == (1, "")
    assert no_key.stderr == "POTAKT_ANTHROPIC_API_KEY is not set in this shell\n"
    assert (batches.calls, gemini.calls) == ([], [])
    assert not runs_root.exists()
    monkeypatch.setenv("POTAKT_ANTHROPIC_API_KEY", KEY)
    monkeypatch.setenv("POTAKT_GEMINI_API_KEY", GEMINI_KEY)

    # 1. §1: the three preflights pass with free, read-only calls; nothing is listed, created or
    # written (a preflight runs no audit: it lists no batches and creates none).
    claude_checks = [
        "key: accepted by api.anthropic.com",
        "clock: within 0 s of api.anthropic.com",
        "model: {model} ({name}), created 2026-10-07T00:00:00Z, lifecycle active",
        "batch: supported",
        "effort high: supported",
        "max_tokens: 128000 (the run asks for 64000)",
        "batch list: readable (0 batches on the first page)",
        PREFLIGHT_PASSED,
    ]
    for model, name in ((HAIKU, "Claude Haiku 5.5"), (OPUS, "Claude Opus 5.5")):
        batches.clock_answers.append(ok(list_page(0)))  # the new workspace potakt-dev is empty
        preflight = step(f"uv run potakt eval preflight --model {model}")
        assert preflight.exit_code == 0, preflight.output
        expected = [line.format(model=model, name=name) for line in claude_checks]
        assert preflight.stdout.splitlines() == expected
    preflight = step("uv run potakt eval preflight --model gemini-3.8-flash")
    assert preflight.exit_code == 0, preflight.output
    assert preflight.stdout.splitlines() == [
        "key: accepted by generativelanguage.googleapis.com",
        "model: models/gemini-3.8-flash (Gemini 3.8 Flash), version 3.8",
        "generateContent: supported",
        "outputTokenLimit: 65536 (the run asks for 64000)",
        PREFLIGHT_PASSED,
    ]
    assert (batches.lists, batches.creates(), gemini.calls) == (0, [], [])
    assert [call.url for call in batches.calls] == [runner_module.CLOCK_URL] * 2
    assert not runs_root.exists()

    # 2. §2 Haiku: the dry run, then --yes (the clock check, the wait and the workspace check
    # before its first batch, one batch, the audit, the summary).
    haiku_dir = dev_runs / HAIKU
    plan = step("uv run potakt eval run --model claude-haiku-5-5 --dev")
    assert plan.exit_code == 0, plan.output
    lines = plan.stdout.splitlines()
    assert lines[:4] == [
        "Test A run plan: claude-haiku-5-5 (development set)",
        f"Runs directory: {haiku_dir}",
        f"Pending (3): {POOL}, {MUSEUM}, {FUEL}",
        "Recorded (0): none",
    ]
    assert lines[4].startswith("Cost upper bound: $0.0570 (3 requests;"), lines[4]
    assert lines[5:] == ["Run again with --yes to send."]
    assert Path(lines[1].removeprefix("Runs directory: ")).parts[-4:] == (
        "runs",
        "dev",
        "round-1",
        HAIKU,
    )
    lists = batches.lists
    haiku = step("uv run potakt eval run --model claude-haiku-5-5 --dev --yes")
    assert haiku.exit_code == 0, haiku.output
    assert haiku.stdout.startswith(f"{WORKSPACE_WAIT}\nbatch msgbatch_01 created for 3 scenarios\n")
    audited(haiku, lists)
    assert batches.creates() == [list(DEV)]
    assert f"{POOL}: recorded (end_turn, valid, recall 1.000)\n" in haiku.stdout
    assert f"{MUSEUM}: recorded (end_turn, invalid, recall 0.000)\n" in haiku.stdout
    haiku_closing = closing_summary(haiku, HAIKU)
    assert "Complete: yes\n" in haiku_closing
    assert (
        f"  {MUSEUM}: en medium, truth 8, invalid (schema), stop end_turn, output 200 "
        "(thinking n/a), "
    ) in haiku_closing
    # ADR-0008 D9: 93's ids are look-alikes of the data's, so the summary's look-alike line names
    # it (its matched count after the replacement is its truth count).
    assert f"{FUEL}: recorded (end_turn, invalid, recall 0.000)\n" in haiku.stdout, haiku.stdout
    assert f"  {FUEL}: el medium, truth 9, invalid (data-level id or attribute), " in haiku_closing
    assert (
        "Recall after look-alike ids (not the gate): 0.652 (15/23); 1 of 2 invalid candidates made "
        f"valid ({FUEL})\n"
    ) in haiku_closing
    assert "Recall: 0.261 (6/23)\n" in haiku_closing

    # 3. §3: eval rescore prints only unchanged lines; eval summary is the closing summary.
    rescored = step(f"uv run potakt eval rescore --dev {RUNBOOK_RUNS}claude-haiku-5-5")
    assert (rescored.exit_code, rescored.stderr) == (0, "")
    assert rescored.stdout == "".join(f"{name}: unchanged\n" for name in DEV)
    summary = step(f"uv run potakt eval summary --dev {RUNBOOK_RUNS}claude-haiku-5-5")
    assert (summary.exit_code, summary.stderr) == (0, "")
    assert summary.stdout == haiku_closing

    # 4. §4 Gemini: the dry run, --yes (91 and 92 the truth, 93 prose), then the checks of §3.
    for name in (POOL, MUSEUM):
        gemini.script[name] = [ok(gemini_response(fenced(truth(name))))]
    gemini.script[FUEL] = [ok(gemini_response(PROSE))]
    plan = step("uv run potakt eval run --model gemini-3.8-flash --dev")
    assert plan.exit_code == 0, plan.output
    assert plan.stdout.splitlines() == [
        "Test A run plan: gemini-3.8-flash (development set)",
        f"Runs directory: {dev_runs / GEMINI}",
        f"Pending (3): {POOL}, {MUSEUM}, {FUEL}",
        "Recorded (0): none",
        GEMINI_COST_LINE,
        "Run again with --yes to send.",
    ]
    calls = len(batches.calls)
    first_gemini = step("uv run potakt eval run --model gemini-3.8-flash --dev --yes")
    assert first_gemini.exit_code == 0, first_gemini.output
    assert first_gemini.stdout.startswith(
        f"{POOL}: recorded (STOP, valid, recall 1.000)\n"
        f"{MUSEUM}: recorded (STOP, valid, recall 1.000)\n"
        f"{FUEL}: recorded (STOP, invalid, recall 0.000)\n"
        "Test A summary: gemini-3.8-flash\n"
    )
    assert gemini.sent() == list(DEV)
    assert len(batches.calls) == calls  # a Gemini run never calls the batch API
    gemini_closing = closing_summary(first_gemini, GEMINI)
    assert "Complete: yes\n" in gemini_closing
    assert f"  {FUEL}: el medium, truth 9, invalid (JSON or fence), stop STOP, " in gemini_closing
    rescored = step(
        f"uv run potakt eval rescore --dev {RUNBOOK_RUNS}gemini-3.8-flash",
    )
    assert (rescored.exit_code, rescored.stdout) == (0, "".join(f"{n}: unchanged\n" for n in DEV))
    summary = step(f"uv run potakt eval summary --dev {RUNBOOK_RUNS}gemini-3.8-flash")
    assert (summary.exit_code, summary.stdout) == (0, gemini_closing)

    # 5. §5 Opus: the dry run, --yes (93 cut by the output budget), then the checks of §3. The
    # reviewer reads 93's stop and output tokens in its row, and the Stops line (ADR-0008 D4).
    opus_dir = dev_runs / OPUS
    plan = step("uv run potakt eval run --model claude-opus-5-5 --dev")
    assert plan.exit_code == 0, plan.output
    lines = plan.stdout.splitlines()
    assert lines[:4] == [
        "Test A run plan: claude-opus-5-5 (development set)",
        f"Runs directory: {opus_dir}",
        f"Pending (3): {POOL}, {MUSEUM}, {FUEL}",
        "Recorded (0): none",
    ]
    assert lines[4].startswith("Cost upper bound: $2.2781 (3 requests;"), lines[4]
    assert lines[5:] == ["Run again with --yes to send."]
    lists = batches.lists
    opus = step("uv run potakt eval run --model claude-opus-5-5 --dev --yes")
    assert opus.exit_code == 0, opus.output
    assert opus.stdout.startswith(f"{WORKSPACE_WAIT}\nbatch msgbatch_02 created for 3 scenarios\n")
    audited(opus, lists)
    assert f"{FUEL}: recorded (max_tokens, invalid, recall 0.000)\n" in opus.stdout
    opus_closing = closing_summary(opus, OPUS)
    assert "Complete: yes\n" in opus_closing
    assert "Stops: end_turn 2, max_tokens 1\n" in opus_closing
    assert (
        f"  {FUEL}: el medium, truth 9, invalid (stop reason), stop max_tokens, output 64000 "
        "(thinking n/a), "
    ) in opus_closing
    rescored = step(f"uv run potakt eval rescore --dev {RUNBOOK_RUNS}claude-opus-5-5")
    assert (rescored.exit_code, rescored.stdout) == (0, "".join(f"{n}: unchanged\n" for n in DEV))
    summary = step(f"uv run potakt eval summary --dev {RUNBOOK_RUNS}claude-opus-5-5")
    assert (summary.exit_code, summary.stdout) == (0, opus_closing)

    # 6. §6 Repairs, Haiku, then "the same for gemini-3.8-flash and claude-opus-5-5": each
    # invalid candidate gets one repair turn, every repair answers the truth.
    gemini.script[FUEL] = [ok(gemini_response(fenced(truth(FUEL))))]
    repairs = {
        HAIKU: ({MUSEUM: "schema", FUEL: "data-level id or attribute"}, "msgbatch_03"),
        GEMINI: ({FUEL: "JSON or fence"}, None),
        OPUS: ({FUEL: "stop reason"}, "msgbatch_04"),
    }
    for model, (classes, batch_id) in repairs.items():
        same = ((HAIKU, model),)
        repair_dir = dev_runs / "repair" / model
        plan = step("uv run potakt eval run --model claude-haiku-5-5 --dev --repair", *same)
        assert plan.exit_code == 0, plan.output
        lines = plan.stdout.splitlines()
        assert lines[:4] == [
            f"Test A run plan: {model} (development set, repair)",
            f"Runs directory: {repair_dir}",
            f"Pending ({len(classes)}): {', '.join(classes)}",
            "Recorded (0): none",
        ]
        if batch_id is None:
            assert lines[4] == GEMINI_COST_LINE
        else:
            assert lines[4] == (
                f"Cost upper bound: ${repair_cost(dev_runs, model, list(classes)):.4f} "
                f"({len(classes)} requests; input: the UTF-8 bytes of every message, output: "
                "max_tokens 64000; batch prices pinned on 2026-11-02)"
            )
        assert lines[5:] == ["Run again with --yes to send."]
        lists, calls = batches.lists, len(gemini.calls)
        repaired = step(
            "uv run potakt eval run --model claude-haiku-5-5 --dev --repair --yes", *same
        )
        assert repaired.exit_code == 0, repaired.output
        if batch_id is None:
            assert gemini.sent()[calls:] == list(classes)
        else:
            created = f"batch {batch_id} created for {len(classes)} scenarios"
            assert repaired.stdout.startswith(f"{WORKSPACE_WAIT}\n{created}\n"), repaired.output
            audited(repaired, lists)
            assert batches.creates()[-1] == list(classes)
        rescored = step(
            f"uv run potakt eval rescore --dev {RUNBOOK_RUNS}repair/claude-haiku-5-5", *same
        )
        assert rescored.exit_code == 0, rescored.output
        assert rescored.stdout == "".join(f"{name}: unchanged\n" for name in classes)
        report = step("uv run potakt eval repairs --model claude-haiku-5-5 --dev", *same)
        assert (report.exit_code, report.stderr) == (0, "")
        assert report.stdout == repairs_text(model, classes)
        assert repaired.stdout.endswith(report.stdout)  # a repair run closes with this report

    # 7. §7 Repeats: --repeat 2, then "the same with --repeat 3 and repeat-3 in both paths";
    # every answer is the truth. Then eval draws.
    for k, batch_id in (("2", "msgbatch_05"), ("3", "msgbatch_06")):
        same = (("--repeat 2", f"--repeat {k}"), ("repeat-2", f"repeat-{k}"))
        folder = dev_runs / f"repeat-{k}" / OPUS
        plan = step("uv run potakt eval run --model claude-opus-5-5 --dev --repeat 2", *same)
        assert plan.exit_code == 0, plan.output
        lines = plan.stdout.splitlines()
        assert lines[:4] == [
            f"Test A run plan: claude-opus-5-5 (development set, repeat {k})",
            f"Runs directory: {folder}",
            f"Pending (3): {POOL}, {MUSEUM}, {FUEL}",
            "Recorded (0): none",
        ]
        assert lines[4].startswith("Cost upper bound: $2.2781 (3 requests;"), lines[4]
        assert lines[5:] == ["Run again with --yes to send."]
        lists = batches.lists
        repeat = step(
            "uv run potakt eval run --model claude-opus-5-5 --dev --repeat 2 --yes", *same
        )
        assert repeat.exit_code == 0, repeat.output
        created = f"batch {batch_id} created for 3 scenarios"
        assert repeat.stdout.startswith(f"{WORKSPACE_WAIT}\n{created}\n"), repeat.output
        audited(repeat, lists)
        repeat_closing = closing_summary(repeat, OPUS)
        assert "Complete: yes\n" in repeat_closing
        assert "Recall: 1.000 (23/23)\n" in repeat_closing
        assert "Stops: end_turn 3\n" in repeat_closing
        rescored = step(
            f"uv run potakt eval rescore --dev {RUNBOOK_RUNS}repeat-2/claude-opus-5-5", *same
        )
        assert (rescored.exit_code, rescored.stdout) == (
            0,
            "".join(f"{name}: unchanged\n" for name in DEV),
        )
        summary = step(
            f"uv run potakt eval summary --dev {RUNBOOK_RUNS}repeat-2/claude-opus-5-5", *same
        )
        assert (summary.exit_code, summary.stdout) == (0, repeat_closing)
    draws = step("uv run potakt eval draws --dev")
    assert (draws.exit_code, draws.stderr) == (0, "")
    ones = "1.000, 1.000, 1.000; mean 1.000, min 1.000, max 1.000"
    assert draws.stdout == (
        "Draws: claude-opus-5-5 (ADR-0008 D8, not the gate)\n"
        "Draw 1 (claude-opus-5-5): recall 0.609 (14/23)\n"
        "Draw 2 (repeat-2/claude-opus-5-5): recall 1.000 (23/23)\n"
        "Draw 3 (repeat-3/claude-opus-5-5): recall 1.000 (23/23)\n"
        "Per scenario (recall in draws 1, 2, 3; mean, min, max):\n"
        f"  {POOL}: {ones}\n"
        f"  {MUSEUM}: {ones}\n"
        f"  {FUEL}: 0.000, 1.000, 1.000; mean 0.667, min 0.000, max 1.000\n"
    )

    # 8. The end state.
    # Every command of the runbook was run, first in the runbook's own order.
    assert list(dict.fromkeys(quoted)) == commands
    assert set(written) >= set(commands)
    # Every batch the fake API holds is recorded, done, in one batches.json of the run's kind.
    recorded: dict[str, list[str]] = {}
    for state in sorted(runs_root.rglob("batches.json")):
        entries = json.loads(state.read_bytes())["batches"]
        assert {entry["state"] for entry in entries} == {"done"}, state
        recorded[state.parent.relative_to(dev_runs).as_posix()] = [e["id"] for e in entries]
    assert recorded == {
        HAIKU: ["msgbatch_01"],
        OPUS: ["msgbatch_02"],
        f"repair/{HAIKU}": ["msgbatch_03"],
        f"repair/{OPUS}": ["msgbatch_04"],
        f"repeat-2/{OPUS}": ["msgbatch_05"],
        f"repeat-3/{OPUS}": ["msgbatch_06"],
    }
    assert sorted(batches.batches) == [f"msgbatch_0{n}" for n in range(1, 7)]
    # One clock check per Claude --yes run and one per Claude preflight (its batch list page).
    assert len(batches.clock_checks) == 8
    # ADR-0008 D4: every Claude request asks for max_tokens 64000.
    for call in batches.calls:
        if call.method == "POST":
            sent = json.loads(call.body or b"{}")["requests"]
            assert {request["params"]["max_tokens"] for request in sent} == {64000}
    files = sorted(path.relative_to(runs_root).as_posix() for path in runs_root.rglob("*"))
    round_1 = "dev/round-1"
    expected: list[str] = []
    claude_dirs = (
        (HAIKU, DEV, "msgbatch_01"),
        (OPUS, DEV, "msgbatch_02"),
        (f"repair/{HAIKU}", (MUSEUM, FUEL), "msgbatch_03"),
        (f"repair/{OPUS}", (FUEL,), "msgbatch_04"),
        (f"repeat-2/{OPUS}", DEV, "msgbatch_05"),
        (f"repeat-3/{OPUS}", DEV, "msgbatch_06"),
    )
    for folder, names, batch_id in claude_dirs:
        expected += [f"{round_1}/{folder}/batches.json"]
        expected += [f"{round_1}/{folder}/batch-{batch_id}.results.jsonl"]
        expected += [f"{round_1}/{folder}/{name}/{file}" for name in names for file in RUN_FILES]
    for folder, names in ((GEMINI, DEV), (f"repair/{GEMINI}", (FUEL,))):
        expected += [
            f"{round_1}/{folder}/{name}/{file}"
            for name in names
            for file in (*RUN_FILES, "received.json")
        ]
    directories = {
        "/".join(Path(path).parts[: depth + 1])
        for path in expected
        for depth in range(len(Path(path).parts) - 1)
    }
    assert files == sorted([*expected, *directories])  # no lock, no *.tmp, nothing under test-a
    assert not (runs_root / "test-a").exists()
    for key in (KEY, GEMINI_KEY):
        assert files_containing(tmp_path, key) == []
        assert not any(key in result.stdout + result.stderr for result in results)
    for model, folders in ((HAIKU, [HAIKU]), (GEMINI, [GEMINI])):
        for name in DEV:
            first = prompt_bytes(DEV_CORPUS_PATH, name, model)
            assert hashlib.sha256(first).hexdigest() == DEV_PAYLOAD_SHA256[(model, name)]
            for folder in folders:
                assert (dev_runs / folder / name / "request.json").read_bytes() == first
    for name in DEV:
        first = prompt_bytes(DEV_CORPUS_PATH, name, OPUS)
        assert hashlib.sha256(first).hexdigest() == DEV_PAYLOAD_SHA256[(OPUS, name)]
        for folder in (OPUS, f"repeat-2/{OPUS}", f"repeat-3/{OPUS}"):
            assert (dev_runs / folder / name / "request.json").read_bytes() == first
    for model, (classes, _) in repairs.items():
        for name in classes:
            first = prompt_bytes(DEV_CORPUS_PATH, name, model)
            recorded_request = (dev_runs / "repair" / model / name / "request.json").read_bytes()
            assert recorded_request == expected_repair(dev_runs, model, name, first)
    assert runs_snapshot() == repository_runs  # the repository's runs: not created, not changed
    assert runner_module.CORPUS_FROZEN is False
