"""Replacing look-alike ids in an invalid candidate (ADR-0008 D9, second point; TASK-005e4).

The corpus truths write ids in Greek capitals that look exactly like Latin letters, and some in
Latin letters only. A candidate that writes one with the other alphabet is invalid at the data
stage; ``replace_lookalike_ids`` puts back the one data id of the same kind that is its
look-alike, so the summary can report the recall after that replacement without changing the gate.
"""

import copy
import functools
import json
import shutil
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from potakt.evaluation import (
    CORPUS_PATH,
    DEV_CORPUS_PATH,
    UNKNOWN_ID_MESSAGES,
    LoadedScenario,
    evaluate_candidate,
    load_scenario,
    replace_lookalike_ids,
)
from potakt.evaluation.test_a import _replace_at  # pyright: ignore[reportPrivateUsage]
from potakt.model.lookalike import skeleton

# (scenario, pointer in truth.json, the id as a candidate writes it). The written ids quote Greek
# capitals verbatim, which ruff reads as Latin look-alikes (RUF001); each line names the letter.
ROWS = (
    ("02-hotel-reception", "/constraints/7/params/windows/0/resource_id", "Y5"),  # Latin Y
    ("03-call-centre", "/constraints/8/params/resource_ids/1", "Α04"),  # noqa: RUF001 Greek Alpha
    ("04-restaurant", "/constraints/6/params/resource_ids/0", "Κ1"),  # noqa: RUF001 Greek Kappa
    ("05-supermarket-checkouts", "/constraints/6/params/resource_ids/1", "T2"),  # Latin T
    ("06-ambulance-crews", "/constraints/8/params/baseline/0/task_id", "09-Π-O"),  # Latin O
    ("06-ambulance-crews", "/constraints/8/params/baseline/0/resource_id", "E03"),  # Latin E
)
SUPERMARKET = "05-supermarket-checkouts"
APART_IDS = "/constraints/6/params/resource_ids"  # 05's apart rule
TAU1 = "\N{GREEK CAPITAL LETTER TAU}1"
# Every Greek capital with a Latin look-alike and that Latin letter, both ways.
TWINS = {
    greek: skeleton(greek) for greek in map(chr, range(0x391, 0x3AA)) if skeleton(greek) != greek
}
TWINS |= {latin: greek for greek, latin in TWINS.items()}


@functools.cache
def scenario(name: str) -> LoadedScenario:
    return load_scenario(CORPUS_PATH / name)


def truth(name: str) -> dict[str, Any]:
    return json.loads((CORPUS_PATH / name / "truth.json").read_text(encoding="utf-8"))


def tokens(pointer: str) -> list[str | int]:
    """The parts of a plain pointer of this file (no escapes), array indices as ints."""
    return [int(part) if part.isdigit() else part for part in pointer[1:].split("/")]


def get_at(document: Any, pointer: str) -> Any:
    for part in tokens(pointer):
        document = document[part]
    return document


def set_at(document: Any, pointer: str, value: object) -> None:
    *parents, last = tokens(pointer)
    for part in parents:
        document = document[part]
    document[last] = value


def written(name: str, *changes: tuple[str, object]) -> str:
    """The truth of ``name`` with each (pointer, value) set, as candidate text."""
    document = truth(name)
    for pointer, value in changes:
        set_at(document, pointer, value)
    return json.dumps(document, ensure_ascii=False)


def test_the_prefixes_are_those_of_the_data_level_messages() -> None:
    assert UNKNOWN_ID_MESSAGES == (
        ("unknown resource id ", "resource"),
        ("unknown task id ", "task"),
    )


@pytest.mark.parametrize(("name", "pointer", "as_written"), ROWS)
def test_a_lookalike_id_is_replaced_by_the_truths_id(
    name: str, pointer: str, as_written: str
) -> None:
    text = written(name, (pointer, as_written))
    before = evaluate_candidate(scenario(name), text)
    assert not before.valid
    assert before.invalid_stage == "data"
    assert get_at(truth(name), pointer) != as_written

    replaced = replace_lookalike_ids(scenario(name), text)

    assert replaced is not None
    assert json.loads(replaced) == truth(name)
    after = evaluate_candidate(scenario(name), replaced)
    assert after.valid
    assert after.matched_count == after.truth_count


@pytest.mark.parametrize(
    "case",
    [
        (),  # the truth: valid, nothing to replace
        "not json",
        "[]",
        '{"id": "x"}',
        ((f"{APART_IDS}/1", "Z9"),),  # no look-alike
        (("/data/resources/source", "other.csv"),),  # not a scenario file
        # The staff file as the tasks: loading fails (stage data_file).
        (("/data/tasks/source", "tameia_prosopiko.csv"),),
    ],
)
def test_a_candidate_with_nothing_to_replace_gives_none(
    case: str | tuple[tuple[str, object], ...],
) -> None:
    # Raw text, or the changes made to 05's truth (read here, never at import).
    text = case if isinstance(case, str) else written(SUPERMARKET, *case)

    assert replace_lookalike_ids(scenario(SUPERMARKET), text) is None


def test_the_data_file_case_fails_at_loading() -> None:
    text = written(SUPERMARKET, ("/data/tasks/source", "tameia_prosopiko.csv"))
    assert evaluate_candidate(scenario(SUPERMARKET), text).invalid_stage == "data_file"


def test_an_id_without_a_lookalike_stays_as_written() -> None:
    text = written(SUPERMARKET, (APART_IDS, ["T1", "Z9"]))

    replaced = replace_lookalike_ids(scenario(SUPERMARKET), text)

    assert replaced is not None
    assert get_at(json.loads(replaced), APART_IDS) == [TAU1, "Z9"]
    assert not evaluate_candidate(scenario(SUPERMARKET), replaced).valid


def test_every_replaceable_id_of_a_candidate_is_replaced_in_one_call() -> None:
    name = "06-ambulance-crews"
    text = written(name, *((pointer, value) for row, pointer, value in ROWS if row == name))

    replaced = replace_lookalike_ids(scenario(name), text)

    assert replaced is not None
    assert json.loads(replaced) == truth(name)


# --- TASK-005e8: look-alike ids in scope conditions (ADR-0008 D2 amendment) ---------------------
# Each truth with every Greek capital of its scope id values written with its Latin look-alike
# (the reviewer's probe): the candidate is invalid at the data stage, and replacing the look-alike
# ids gives back a valid candidate that matches every truth constraint.

FUEL = "93-fuel-station"
# (scenario, the scope id pointers with their values made Latin), from the truths.
SCOPE_ROWS = (
    ("02-hotel-reception", (("/constraints/8/scope/resources/0/value", "Y2"),)),  # Latin Y
    ("05-supermarket-checkouts", (("/constraints/8/scope/resources/0/value", "T4"),)),  # Latin T
    ("06-ambulance-crews", (("/constraints/10/scope/resources/0/value", "E05"),)),  # Latin E
    (
        FUEL,
        (
            ("/constraints/7/scope/resources/0/value", "K2"),  # Latin K
            ("/constraints/8/scope/resources/0/value", ["K2", "K6"]),
            ("/constraints/9/scope/resources/0/value", "K5"),
        ),
    ),
)


@functools.cache
def any_scenario(name: str) -> LoadedScenario:
    """A corpus or a development scenario (``93-fuel-station`` is a development one)."""
    corpus = DEV_CORPUS_PATH if (DEV_CORPUS_PATH / name).is_dir() else CORPUS_PATH
    return load_scenario(corpus / name)


def any_truth(name: str) -> dict[str, Any]:
    return json.loads((any_scenario(name).directory / "truth.json").read_text(encoding="utf-8"))


def scope_written(name: str, *changes: tuple[str, object]) -> str:
    """The truth of ``name`` (corpus or development set) with each (pointer, value) set."""
    document = any_truth(name)
    for pointer, value in changes:
        set_at(document, pointer, value)
    return json.dumps(document, ensure_ascii=False)


@pytest.mark.parametrize(("name", "changes"), SCOPE_ROWS, ids=[row[0] for row in SCOPE_ROWS])
def test_lookalike_scope_ids_are_replaced_by_the_truths_ids(
    name: str, changes: tuple[tuple[str, object], ...]
) -> None:
    text = scope_written(name, *changes)
    before = evaluate_candidate(any_scenario(name), text)
    assert not before.valid
    assert before.invalid_stage == "data"
    for pointer, value in changes:
        assert get_at(any_truth(name), pointer) != value

    replaced = replace_lookalike_ids(any_scenario(name), text)

    assert replaced is not None
    assert json.loads(replaced) == any_truth(name)
    after = evaluate_candidate(any_scenario(name), replaced)
    assert after.valid
    assert after.matched_count == after.truth_count


def test_the_fuel_station_and_the_hotel_recover_every_rule() -> None:
    # The probe's numbers: 93 matched 9 of 9 and 02 8 of 8 after the replacement (6 of 9 and
    # 7 of 8, valid, before TASK-005e8, when the replacement found nothing).
    for name, expected in ((FUEL, 9), ("02-hotel-reception", 8)):
        changes = next(row for row in SCOPE_ROWS if row[0] == name)[1]
        replaced = replace_lookalike_ids(any_scenario(name), scope_written(name, *changes))
        assert replaced is not None
        after = evaluate_candidate(any_scenario(name), replaced)
        assert (after.valid, after.matched_count, after.truth_count) == (True, expected, expected)


def test_a_scope_value_without_a_lookalike_or_not_a_string_stays_as_written() -> None:
    rena, both, manolis = (f"/constraints/{i}/scope/resources/0/value" for i in (7, 8, 9))
    text = scope_written(FUEL, (rena, "zz-no-such"), (both, ["K2", "K6"]), (manolis, 5))
    assert [issue.path for issue in evaluate_candidate(any_scenario(FUEL), text).issues] == [
        rena,
        f"{both}/0",
        f"{both}/1",
        manolis,
    ]

    replaced = replace_lookalike_ids(any_scenario(FUEL), text)

    assert replaced is not None
    document = json.loads(replaced)
    assert get_at(document, both) == get_at(any_truth(FUEL), both)  # the look-alikes replaced
    assert get_at(document, rena) == "zz-no-such"
    assert get_at(document, manolis) == 5
    assert not evaluate_candidate(any_scenario(FUEL), replaced).valid
    only_unreplaceable = scope_written(FUEL, (rena, "zz-no-such"), (manolis, 5))
    assert replace_lookalike_ids(any_scenario(FUEL), only_unreplaceable) is None


def test_a_data_file_column_binding_is_never_replaced(tmp_path: Path) -> None:
    # Self-review (code-review, Important): an unknown id read from a CSV file is reported at the
    # column binding (/params/source/resource_id), a column name the candidate wrote. Here that
    # name is a look-alike of the resource id K1, and it must still stay as written.
    name = "04-restaurant"
    folder = tmp_path / name
    shutil.copytree(CORPUS_PATH / name, folder)
    column = "\N{GREEK CAPITAL LETTER KAPPA}1"
    header, *rows = (folder / "time_off.csv").read_text(encoding="utf-8").splitlines()
    ids = ["Z9", *(row.split(",")[0] for row in rows[1:])]  # Z9: an unknown id in the file
    lines = [f"{header},{column}", *(f"{row},{id_}" for row, id_ in zip(rows, ids, strict=True))]
    (folder / "time_off.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    loaded = load_scenario(folder)
    pointer = "/constraints/4/params/source/resource_id"
    text = written(name, (pointer, column))
    before = evaluate_candidate(loaded, text)
    assert before.invalid_stage == "data"
    assert [issue.path for issue in before.issues] == [pointer]

    assert replace_lookalike_ids(loaded, text) is None


@st.composite
def flipped(draw: st.DrawFn) -> tuple[str, str, str]:
    """A row of ``ROWS`` with one look-alike letter of the truth's id flipped to its twin."""
    name, pointer, _ = draw(st.sampled_from(ROWS))
    original = cast(str, get_at(truth(name), pointer))
    positions = [index for index, letter in enumerate(original) if letter in TWINS]
    index = draw(st.sampled_from(positions))
    changed = original[:index] + TWINS[original[index]] + original[index + 1 :]
    return name, pointer, changed


@settings(deadline=None, max_examples=40)
@given(flipped())
def test_any_flipped_lookalike_letter_is_put_back(case: tuple[str, str, str]) -> None:
    name, pointer, changed = case

    replaced = replace_lookalike_ids(scenario(name), written(name, (pointer, changed)))

    assert replaced is not None
    assert json.loads(replaced) == truth(name)


# --- the JSON pointer helper (RFC 6901) ---------------------------------------------------------

DOCUMENT = {
    "a": [TAU1],
    "b/c": TAU1,
    "d~e": TAU1,
    "f": {"source": "x.csv"},
    "g~1h": TAU1,
    "g/h": {"not": "a string"},
}


@pytest.mark.parametrize(
    ("pointer", "path"),
    [("/a/0", ("a", 0)), ("/b~1c", ("b/c",)), ("/d~0e", ("d~e",)), ("/g~01h", ("g~1h",))],
)
def test_a_pointer_to_a_lookalike_string_replaces_it(
    pointer: str, path: tuple[str | int, ...]
) -> None:
    document = copy.deepcopy(DOCUMENT)

    assert _replace_at(document, pointer, frozenset({"T1"}))

    node: Any = document
    for part in path:
        node = node[part]
    assert node == "T1"
    assert document != DOCUMENT


@pytest.mark.parametrize(
    "pointer",
    [
        "/a/00",
        "/a/5",
        "/a/-1",
        "/a/\N{ARABIC-INDIC DIGIT ZERO}",  # a decimal digit, but not ASCII
        "/f",
        "/a/0/x",
        "/a/0/x/y",
        "/missing",
        "",
        "/",
    ],
)
def test_a_pointer_that_leads_to_no_string_replaces_nothing(pointer: str) -> None:
    document = copy.deepcopy(DOCUMENT)

    assert not _replace_at(document, pointer, frozenset({"T1"}))

    assert document == DOCUMENT
