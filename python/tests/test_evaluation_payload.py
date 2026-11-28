"""The Test A request payloads (ADR-0007 §7 «Models», «Settings»; TASK-005c1 D5).

Field names from the official API references, looked up on 2026-11-02: Anthropic Messages API
(``model``, ``max_tokens``, ``system``, ``messages``, ``output_config.effort``) and Gemini
``generateContent`` (``systemInstruction``, ``contents``, ``generationConfig.maxOutputTokens``).
"""

import functools
import hashlib
import json
import shutil
from pathlib import Path
from typing import cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import potakt.evaluation.runner as runner_module
import potakt.evaluation.test_a as test_a_module
from potakt.evaluation import (
    CORPUS_PATH,
    DEV_CORPUS_PATH,
    INSTRUCTION_PATH,
    REGISTERED_MODELS,
    STRONG_MODEL,
    Prompt,
    UnknownModelError,
    load_scenario,
    render_payload,
    render_test_a,
    repair_payload,
    repair_text,
    request_payload,
)
from potakt.evaluation.test_a import ANTHROPIC_MAX_TOKENS, GEMINI_MAX_OUTPUT_TOKENS

PROMPT = Prompt(system="Answer with JSON.\n", user="## Request\n\nPlan the week, Μαρία.\n")


def test_the_strong_model_is_opus() -> None:
    assert STRONG_MODEL == "claude-opus-5-5"


def test_opus_payload() -> None:
    assert request_payload(PROMPT, "claude-opus-5-5") == {
        "model": "claude-opus-5-5",
        "max_tokens": 64000,
        "system": PROMPT.system,
        "messages": [{"role": "user", "content": PROMPT.user}],
        "output_config": {"effort": "high"},
    }


def test_haiku_payload_has_the_same_limit_and_the_documented_effort() -> None:
    # Anthropic documents effort for claude-haiku-5-5, so ADR §7 sends it ("as above": high).
    # TASK-005c3g G8: the same output budget for every model (thinking shares it).
    assert request_payload(PROMPT, "claude-haiku-5-5") == {
        "model": "claude-haiku-5-5",
        "max_tokens": 64000,
        "system": PROMPT.system,
        "messages": [{"role": "user", "content": PROMPT.user}],
        "output_config": {"effort": "high"},
    }


def test_gemini_gets_the_gemini_payload() -> None:
    # The Gemini model is part of the URL, not of the body.
    assert request_payload(PROMPT, "gemini-3.8-flash") == {
        "systemInstruction": {"parts": [{"text": PROMPT.system}]},
        "contents": [{"role": "user", "parts": [{"text": PROMPT.user}]}],
        "generationConfig": {"maxOutputTokens": 64000},
    }


def test_every_model_has_the_same_output_budget() -> None:
    assert ANTHROPIC_MAX_TOKENS == {"claude-opus-5-5": 64000, "claude-haiku-5-5": 64000}
    assert GEMINI_MAX_OUTPUT_TOKENS == 64000


@pytest.mark.parametrize(
    "model",
    ["claude-sonnet-5-5", "claude-opus-5", "claude-", "gemini-2.5-flash", "any-other-id", ""],
)
def test_a_model_that_is_not_registered_is_refused(model: str) -> None:
    # TASK-005c2 E3: only the three pre-registered ids, listed in run order in the message.
    with pytest.raises(UnknownModelError) as caught:
        request_payload(PROMPT, model)

    assert str(caught.value) == (
        f"no pre-registered Test A settings for {model!r}; "
        "use claude-haiku-5-5, gemini-3.8-flash or claude-opus-5-5"
    )


@pytest.mark.parametrize("model", ["claude-opus-5-5", "claude-haiku-5-5", "gemini-3.8-flash"])
def test_payloads_carry_no_credentials_tools_or_sampling(model: str) -> None:
    text = render_payload(request_payload(PROMPT, model)).lower()

    for word in ("key", 'token"', "authorization", "tools", "temperature", "top_p", "top_k"):
        assert word not in text, word
    assert "thinking" not in text  # left to the API default


def test_render_payload_is_sorted_indented_utf8_json_with_a_final_newline() -> None:
    text = render_payload(request_payload(PROMPT, "claude-opus-5-5"))

    assert text.endswith("}\n")
    assert "Μαρία" in text  # not escaped
    assert json.loads(text) == request_payload(PROMPT, "claude-opus-5-5")
    assert text == json.dumps(json.loads(text), indent=2, ensure_ascii=False, sort_keys=True) + "\n"


# --- TASK-005c3g G8: all 30 request.json payloads pinned -------------------------------------
# The SHA-256 of render_payload(request_payload(render_test_a(scenario), model)) as UTF-8, the
# exact bytes of each request.json, re-rendered on 2026-11-28 (TASK-005e8: the schema section
# states that ids in scope conditions are data ids; 10 scenarios x 3 models). A changed byte in
# the prompt, a CSV, the schema or the code that builds a payload changes one of them.

PINS = """
claude-haiku-5-5
  01-pharmacy c3965023cf8782f6595beca37810fe9039b3ddde57a023d4dd1d9afb5c8b227b
  02-hotel-reception 02fcf9f4238c0f011e29015a34a40e84e602d4d054d760d28a0178ba39e7c80b
  03-call-centre db2255245e9668b450c78184e573552b09ec3af8d5eb64e9900210e3fe493c74
  04-restaurant ed9e84e0ba3e188e5c4afba32a800eccb4210919f34dc12b7552efe2ef8f5f9b
  05-supermarket-checkouts 2e41c154f5aaa5314200fec4be4429e626df0d2fad5ea9eb63304a7f6e683629
  06-ambulance-crews 6365a597cd8fcd3f6d47806aaa19753d71f60bdf366b8b4f4785ab5a41514e99
  07-security-guards 85dc88ea4e492f76d6b79fc14b015dadeab7579f2d1cbd188ab51d55191962df
  08-warehouse 268817e00854ab95364f658836962e8844e552a4dac22724bb88bd9f479c239b
  09-care-home b6d10bb26eee54bd0fd73862e841872c6ca36adc8a584df4a55ddb0b30f804f8
  10-municipal-nursery 66893388a09a52dfa0c4a79cf483175dfa860227977e2113fa0b4c1f40881262
gemini-3.8-flash
  01-pharmacy 141bf8c4aec24d923685c77141bb20c975bb1ab78721767370a589b9c9f82a1c
  02-hotel-reception 152b22a5b93dd533590779c70bfb4fd1d532a00badc2d5ed844dbac180140615
  03-call-centre 584bcc7c757df1e04cda59bea2ddcb6737943b499052673a15273dc2a63dda03
  04-restaurant f0511e745010e6daefe389fb333c194aedf9e03f1c8b7167ae3f8fc0523acbd5
  05-supermarket-checkouts cfb791be39edfab02726c728a22ce2c7a9afd3d55860f67ce523fc577e71f228
  06-ambulance-crews a1b6748c5b3c84d7e825c649b92eb8a9a05c40c075e27283859a2781554b4ad9
  07-security-guards 858e1298cf96257be3b5bb5435e377408fb029499e4d8593bdccf15079874dc9
  08-warehouse 1fa2a24d3e876fc96b3e9c8f4d2c18bb34ce4883b562ba69647210a30bea9c2d
  09-care-home e2882852a6d8bf5f088332c92dff893373123d5890196fb6d3ef582216df0352
  10-municipal-nursery 5eef601e813ebff02aff8898a2deabb4199c3626f56aacc4f6e712325094c1a8
claude-opus-5-5
  01-pharmacy 6339ec7168529b782c39021e22c82baa03dffae80969e06fba1f65112197ad3c
  02-hotel-reception 9befe3379421125f1f8c539067ee2fb91e3c2bdbcea49a5e39ec65d4d01114b7
  03-call-centre 357690902245e58de25c7ad287f1c9a362eaa42c99a26c6a1cc258ef9ce6c090
  04-restaurant 50c8de589ed340fefd84517c86499a24b0256a35aa469cab593a2145a1271735
  05-supermarket-checkouts 27be5e1509f92d4bc8c3c3252b38ffeb194b1cc355f38eeb692fe0ee9520048a
  06-ambulance-crews eb20e311586e39048ff7eeac60b054f9d79b084b4bf8c237a73c35317e0c560b
  07-security-guards 95e2f0b34db59148c35e00190e7bbf21a9bfe24fd8f06ad0e345df223354f99d
  08-warehouse 1a2346f770d122da00c86a496b7d31591397e006f800f565b4802ee4135fbb9b
  09-care-home 025a8ae29f3a529d00d57cff615dae20e464314d72b6c4ce6e7153d3f3e33155
  10-municipal-nursery 9fa92b6f2d2a5923a693679bd4d059610e7d7aaddad27ba3903b1e14820ca2e4
"""


def _pins(text: str) -> dict[tuple[str, str], str]:
    """``PINS`` read: a model line, then its indented ``<scenario> <sha256>`` lines."""
    pins: dict[tuple[str, str], str] = {}
    model = ""
    for line in text.strip().splitlines():
        if not line.startswith(" "):
            model = line
            continue
        name, digest = line.split()
        pins[(model, name)] = digest
    return pins


PINNED_PAYLOADS = _pins(PINS)


def payload_sha256(corpus: Path, name: str, model: str) -> str:
    """The SHA-256 of the request.json bytes of ``name`` for ``model`` (``eval prompt``)."""
    payload = request_payload(render_test_a(load_scenario(corpus / name)), model)
    return hashlib.sha256(render_payload(payload).encode("utf-8")).hexdigest()


def test_the_pins_cover_every_scenario_and_model() -> None:
    names = sorted(
        (path.name for path in CORPUS_PATH.iterdir() if (path / "scenario.json").is_file()),
        key=lambda name: name.encode("utf-8"),
    )
    assert sorted(PINNED_PAYLOADS) == sorted(
        (model, name) for model in REGISTERED_MODELS for name in names
    )
    assert len(PINNED_PAYLOADS) == 30


def test_the_runner_checks_requests_against_exactly_this_table() -> None:
    # TASK-005c3h H7: the runner's pins (checked when each request is built) are these 30.
    assert dict(runner_module.PAYLOAD_SHA256) == PINNED_PAYLOADS  # both ways: dict equality
    assert len(runner_module.PAYLOAD_SHA256) == 30


@pytest.mark.parametrize(("model", "name"), sorted(PINNED_PAYLOADS))
def test_each_payload_is_pinned(model: str, name: str) -> None:
    assert payload_sha256(CORPUS_PATH, name, model) == PINNED_PAYLOADS[(model, name)]


def test_a_changed_byte_in_a_csv_changes_the_pinned_payload(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    shutil.copytree(CORPUS_PATH / "01-pharmacy", corpus / "01-pharmacy")
    csv = sorted((corpus / "01-pharmacy").glob("*.csv"))[0]
    data = bytearray(csv.read_bytes())
    data[-2] = data[-2] ^ 1  # one bit of the last character before the final line break
    csv.write_bytes(bytes(data))

    for model in REGISTERED_MODELS:
        assert (
            payload_sha256(corpus, "01-pharmacy", model) != PINNED_PAYLOADS[(model, "01-pharmacy")]
        )


def test_a_changed_byte_in_the_prompt_changes_the_pinned_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    prompt = tmp_path / "test-a.md"
    prompt.write_bytes(INSTRUCTION_PATH.read_bytes().replace(b"JSON", b"JSOM", 1))
    assert prompt.read_bytes() != INSTRUCTION_PATH.read_bytes()
    monkeypatch.setattr(test_a_module, "INSTRUCTION_PATH", prompt)

    for model in REGISTERED_MODELS:
        assert (
            payload_sha256(CORPUS_PATH, "01-pharmacy", model)
            != PINNED_PAYLOADS[(model, "01-pharmacy")]
        )


# --- TASK-005e6 decision 3: the nine development payloads pinned (ADR-0008 D1, Appendix A) ------
# The same SHA-256 for each request.json of the development set, re-rendered on 2026-11-28
# (TASK-005e8; first rendered on 2026-11-27 by the reviewer; 3 scenarios x 3 models).

DEV_PINS = """
claude-haiku-5-5
  91-swimming-pool 4db9c3f793befcdfa38b6d6191c7796a29c0034fe6827a88a3ec6b37a5d6d0e7
  92-museum-front-desk 136a1a68ab81b9bdb6fd10c0b287d8779af5a041119a966dc0bf347055806798
  93-fuel-station 71be891acc0b80999da4961b62af15b2eeb200a761b87af76e67655c59b8c7cb
gemini-3.8-flash
  91-swimming-pool c0b593feb6ce610051ab0e16eeee30cb4c20ed80146b515cfb739f45b6b02135
  92-museum-front-desk cf2cf573a5d570f356086c48760555b66e2e864f51ea416db6cfc30a5a2ca6fb
  93-fuel-station faa452e86df8fd4206c93c1e18ee3d6572404cf37c3de90208087cdefcfe96e6
claude-opus-5-5
  91-swimming-pool cf949756110e6cdd854a68084fd47b575b442e61796786797ba15a315e26182a
  92-museum-front-desk cc6cbdb680e60836b87192453cc3dc48e12c928c114c040a144bdec3f45bf9c1
  93-fuel-station 3901f3f47e17605d0950dafc9b90605e367215eaa66c043bda80289b51a69747
"""

DEV_PINNED_PAYLOADS = _pins(DEV_PINS)


def test_the_dev_pins_cover_every_development_scenario_and_model() -> None:
    names = sorted(
        (path.name for path in DEV_CORPUS_PATH.iterdir() if (path / "scenario.json").is_file()),
        key=lambda name: name.encode("utf-8"),
    )
    assert names == ["91-swimming-pool", "92-museum-front-desk", "93-fuel-station"]
    assert sorted(DEV_PINNED_PAYLOADS) == sorted(
        (model, name) for model in REGISTERED_MODELS for name in names
    )
    assert len(DEV_PINNED_PAYLOADS) == 9


def test_the_runner_checks_development_requests_against_exactly_this_table() -> None:
    assert dict(runner_module.DEV_PAYLOAD_SHA256) == DEV_PINNED_PAYLOADS  # both ways
    assert len(runner_module.DEV_PAYLOAD_SHA256) == 9


@pytest.mark.parametrize(("model", "name"), sorted(DEV_PINNED_PAYLOADS))
def test_each_development_payload_is_pinned(model: str, name: str) -> None:
    assert payload_sha256(DEV_CORPUS_PATH, name, model) == DEV_PINNED_PAYLOADS[(model, name)]


def test_the_corpus_and_development_tables_share_no_scenario() -> None:
    corpus = {name for _, name in runner_module.PAYLOAD_SHA256}
    development = {name for _, name in runner_module.DEV_PAYLOAD_SHA256}

    assert len(corpus) == 10
    assert len(development) == 3
    assert corpus & development == set()


def test_a_changed_byte_in_a_development_csv_changes_its_payload(tmp_path: Path) -> None:
    # 93-fuel-station's CSV files are windows-1253: one bit of a digit keeps them decodable.
    corpus = tmp_path / "dev"
    shutil.copytree(DEV_CORPUS_PATH / "93-fuel-station", corpus / "93-fuel-station")
    csv = corpus / "93-fuel-station" / "ypalliloi.csv"
    data = bytearray(csv.read_bytes())
    data[-2] = data[-2] ^ 1  # one bit of the last character before the final line break
    csv.write_bytes(bytes(data))

    for model in REGISTERED_MODELS:
        assert (
            payload_sha256(corpus, "93-fuel-station", model)
            != DEV_PINNED_PAYLOADS[(model, "93-fuel-station")]
        )


ADR_0008 = (
    Path(__file__).resolve().parents[2] / "docs" / "adr" / "0008-phase-0-protocol-revision.md"
)


def test_appendix_a_names_both_payload_tables_with_their_sizes() -> None:
    text = ADR_0008.read_text(encoding="utf-8")
    appendix = " ".join(text[text.index("## Appendix A") :].split())

    assert "Payloads: the 30 values of `PAYLOAD_SHA256`" in appendix
    assert "Development payloads: the 9 values of `DEV_PAYLOAD_SHA256`" in appendix
    assert (len(runner_module.PAYLOAD_SHA256), len(runner_module.DEV_PAYLOAD_SHA256)) == (30, 9)


# --- TASK-005e5 decision 5: the repair request is the pinned first request plus two turns ------

SCENARIO_NAMES = sorted({name for _, name in PINNED_PAYLOADS}, key=lambda n: n.encode("utf-8"))
ANSWER = '```json\n{"schema_version": "0.2", "title": "Μαρία"}\n```'
ISSUES = (("/", "the answer did not end normally (stop: max_tokens)"), ("/id", "x\ny"))


@functools.cache
def first_payload_text(model: str, name: str) -> str:
    """The rendered first request of a corpus scenario (its pin is checked by the test)."""
    return render_payload(request_payload(render_test_a(load_scenario(CORPUS_PATH / name)), model))


def turns_key(model: str) -> str:
    return "messages" if model.startswith("claude-") else "contents"


def expected_turns(model: str, answer: str, issues: tuple[tuple[str, str], ...]) -> list[object]:
    """The two turns that ADR-0008 D7 appends, as the API references name the roles."""
    text = repair_text(issues)
    if model.startswith("claude-"):
        return [{"role": "assistant", "content": answer}, {"role": "user", "content": text}]
    return [
        {"role": "model", "parts": [{"text": answer}]},
        {"role": "user", "parts": [{"text": text}]},
    ]


def check_repair_payload(
    model: str, name: str, answer: str, issues: tuple[tuple[str, str], ...]
) -> None:
    text = first_payload_text(model, name)
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == PINNED_PAYLOADS[(model, name)]
    first = json.loads(text)

    payload = repair_payload(first, model, answer, issues)

    key = turns_key(model)
    turns = cast(list[object], payload[key])
    assert {**payload, key: turns[:-2]} == first  # nothing else changes
    assert turns[-2:] == expected_turns(model, answer, issues)
    assert json.loads(render_payload(payload)) == payload
    assert render_payload(first) == text  # the first payload itself is untouched (a deep copy)


@pytest.mark.parametrize(("model", "name"), sorted(PINNED_PAYLOADS))
def test_a_repair_request_is_the_pinned_first_request_plus_two_turns(model: str, name: str) -> None:
    check_repair_payload(model, name, ANSWER, ISSUES)


@settings(deadline=None, max_examples=60)
@given(
    model=st.sampled_from(REGISTERED_MODELS),
    name=st.sampled_from(SCENARIO_NAMES),
    answer=st.text(min_size=1).filter(str.strip),
    issues=st.lists(st.tuples(st.text(), st.text()), max_size=8).map(tuple),
)
def test_any_repair_request_keeps_the_first_request_and_appends_two_turns(
    model: str, name: str, answer: str, issues: tuple[tuple[str, str], ...]
) -> None:
    check_repair_payload(model, name, answer, issues)


def test_the_gemini_turn_of_the_answer_has_the_role_model() -> None:
    first = json.loads(first_payload_text("gemini-3.8-flash", "01-pharmacy"))

    payload = repair_payload(first, "gemini-3.8-flash", ANSWER, ISSUES)

    turns = cast(list[dict[str, object]], payload["contents"])
    assert [turn["role"] for turn in turns] == ["user", "model", "user"]
    assert "thoughtSignature" not in render_payload(payload)


def test_a_repair_request_of_an_unregistered_model_is_refused() -> None:
    with pytest.raises(UnknownModelError):
        repair_payload({"messages": []}, "claude-sonnet-5-5", ANSWER, ISSUES)
