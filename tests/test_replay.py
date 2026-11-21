"""The replay harness: a recorded conversation, run offline, and checked."""

import json

import pytest

from hari_lari_expense_tracking import replay
from hari_lari_expense_tracking.cli import main
from hari_lari_expense_tracking.schema import MessageKind

from .conftest import make_expense, make_result


def reading(**kwargs) -> dict:
    return make_result(**kwargs).classification.model_dump(mode="json")


def photo(message_id: int, *readings: dict, caption: str = "") -> dict:
    message = {
        "message_id": message_id,
        "sender": "Ray",
        "photo": {"file_id": f"file-{message_id}", "readings": list(readings)},
    }
    if caption:
        message["caption"] = caption
    return message


def case(messages: list[dict], expect: dict | None = None, **extra) -> replay.Case:
    return replay.Case.model_validate(
        {"name": "t", "messages": messages, "expect": expect or {}, **extra}
    )


async def run(the_case: replay.Case) -> tuple[replay.ReplayResult, list[str]]:
    result = await replay.run_case(the_case)
    return result, replay.check(result)


async def test_a_lone_bill_is_filed_and_the_expectations_pass():
    the_case = case(
        [photo(10, reading(document_type="bill"))],
        {"rows": [{"amount_k_idr": 103, "vendor": "test", "bill_sent": True}], "questions": 0},
    )

    result, problems = await run(the_case)

    assert problems == []
    assert [str(d.outcome).split(":")[0] for d in result.deliveries] == ["created expense"]
    assert replay.verdict(the_case, problems) == "PASS"


async def test_nothing_is_written_anywhere_but_memory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    await run(case([photo(10, reading())]))

    assert list(tmp_path.iterdir()) == []


async def test_an_unsure_reading_is_asked_about_and_a_typed_ok_answers_it():
    the_case = case(
        [
            photo(10, reading(confidence=0.5, document_type="bill")),
            {"message_id": 12, "sender": "Ray", "text": "ok", "reply_to_question_about": 10},
        ],
        {"rows": [{"amount_k_idr": 103}], "questions": 1},
    )

    result, problems = await run(the_case)

    assert problems == []
    assert str(result.deliveries[0].outcome).startswith("asked human")


async def test_the_bots_replies_are_numbered_apart_from_the_peoples_messages():
    result, _ = await run(case([photo(335, reading(confidence=0.5)), photo(336, reading())]))

    first, second = result.deliveries
    assert [sent.message_id for sent in first.said] == [replay.BOT_ID_BASE + 1]
    assert second.outcome is not None, "message 336 was delivered under its own number"


async def test_a_reply_to_a_question_the_bot_never_asked_is_a_warning_not_a_failure():
    """The bot behaves differently from when this was recorded; the rows will say if it matters."""
    the_case = case(
        [{"message_id": 12, "sender": "Ray", "text": "ok", "reply_to_question_about": 10}]
    )

    result, problems = await run(the_case)

    assert problems == []
    assert any("which the bot did not ask" in warning for warning in result.warnings)


async def test_a_wrong_row_a_missing_row_and_an_extra_row_are_each_named():
    the_case = case(
        [photo(10, reading())],
        {"rows": [{"amount_k_idr": 999}], "questions": 2},
    )

    _, problems = await run(the_case)

    assert "no row matches: amount_k_idr=999" in problems
    assert any(problem.startswith("unexpected row") for problem in problems)
    assert "expected 2 question(s), the bot asked 0" in problems


async def test_rows_not_listed_are_allowed_when_the_case_says_so():
    the_case = case(
        [photo(10, reading())],
        {"rows": [{"amount_k_idr": 103}], "rows_exact": False},
    )

    _, problems = await run(the_case)

    assert problems == []


def test_an_expectation_can_give_up_a_row_another_one_needs():
    """The looser expectation is listed first and must not take the only row the stricter fits."""
    base = {
        "expense_id": "exp_1",
        "expense_date": "2026-01-01",
        "category_1": "Construction",
        "category_2": "Construction Materials",
        "description": "x",
        "vendor": "v",
        "amount_k_idr": 103,
    }
    rows = [
        replay.ExpenseRecord.model_validate({**base, "bill_sent": True}),
        replay.ExpenseRecord.model_validate({**base, "expense_id": "exp_2", "bill_sent": False}),
    ]
    wanted = [
        replay.RowExpect(amount_k_idr=103),
        replay.RowExpect(amount_k_idr=103, bill_sent=True),
    ]

    assigned = replay._assign(wanted, rows)

    assert assigned == [1, 0]


async def test_a_message_outcome_is_checked_by_substring():
    the_case = case([photo(10, reading())], {"outcomes": {"10": "created expense", "11": "x"}})

    _, problems = await run(the_case)

    assert problems == ["message 11: expected 'x', got '(no outcome)'"]


async def test_a_case_announced_as_failing_is_xfail_until_it_passes():
    failing = case([photo(10, reading())], {"rows": []}, known_failing="u8")
    passing = case([photo(10, reading())], {"rows_exact": False}, known_failing="u8")

    _, bad = await run(failing)
    _, good = await run(passing)

    assert replay.verdict(failing, bad) == "XFAIL"
    assert replay.verdict(passing, good) == "XPASS"


async def test_a_photo_with_no_recorded_reading_fails_the_case_and_says_which():
    result, problems = await run(case([photo(10)]))

    assert any("message 10 failed" in problem and "LookupError" in problem for problem in problems)
    assert any("file-10" in warning for warning in result.warnings)


def test_asking_the_same_thing_about_one_receipt_twice_is_a_repeated_question():
    asked = [
        replay.Asked(335, "confidence 0.55 is below 0.75", 336),
        replay.Asked(335, "covers more than one kind of expense: wood and laundry", 340),
        replay.Asked(335, "covers more than one kind of expense: wood and laundry", 344),
        replay.Asked(337, "confidence 0.60 is below 0.75", 338),
    ]

    problems = replay.repeated_questions(asked)

    assert len(problems) == 1
    assert "message 335" in problems[0]


def test_the_same_reason_with_different_figures_is_still_the_same_question():
    asked = [
        replay.Asked(1, "confidence 0.55 is below 0.75", 2),
        replay.Asked(1, "confidence 0.61 is below 0.75", 3),
    ]

    assert len(replay.repeated_questions(asked)) == 1


def test_a_typo_in_a_case_file_is_an_error_not_a_check_that_never_runs():
    with pytest.raises(ValueError, match="expct|extra"):
        replay.Case.model_validate({"messages": [], "expct": {}})


def test_cases_are_found_by_path_directory_or_bare_name(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    (tmp_path / "b.json").write_text("{}")

    assert len(replay.find_cases([], tmp_path)) == 2
    assert replay.find_cases(["b"], tmp_path) == [tmp_path / "b.json"]
    assert replay.find_cases([str(tmp_path / "a.json")], tmp_path) == [tmp_path / "a.json"]
    with pytest.raises(FileNotFoundError):
        replay.find_cases(["nope"], tmp_path)


def test_the_command_exits_zero_on_a_pass_and_one_on_a_failure(tmp_path, capsys):
    passing = {
        "messages": [photo(10, reading())],
        "expect": {"rows": [{"amount_k_idr": 103}]},
    }
    failing = {**passing, "expect": {"rows": [{"amount_k_idr": 1}]}}
    (tmp_path / "ok.json").write_text(json.dumps(passing))
    (tmp_path / "bad.json").write_text(json.dumps(failing))

    assert main(["replay", str(tmp_path / "ok.json")]) == 0
    out = capsys.readouterr().out
    assert "=> PASS" in out
    assert "created expense" in out

    assert main(["replay", str(tmp_path / "bad.json")]) == 1
    assert "FAIL no row matches" in capsys.readouterr().out


def test_an_announced_failure_does_not_fail_the_command(tmp_path, capsys):
    announced = {
        "known_failing": "u8-per-bill",
        "messages": [photo(10, reading())],
        "expect": {"rows": []},
    }
    (tmp_path / "x.json").write_text(json.dumps(announced))

    assert main(["replay", str(tmp_path / "x.json")]) == 0
    out = capsys.readouterr().out
    assert "=> XFAIL" in out
    assert "u8-per-bill" in out


def test_the_command_says_so_when_there_is_nothing_to_replay(tmp_path, capsys):
    assert main(["replay", "--corpus", str(tmp_path)]) == 1
    assert "No cases" in capsys.readouterr().out


async def test_an_inconclusive_photo_with_no_reading_of_the_expense_still_replays():
    unreadable = reading(kind=MessageKind.INCONCLUSIVE, expense=None, note="unreadable")

    result, problems = await run(case([photo(10, unreadable)], {"questions": 1, "rows": []}))

    assert problems == []
    assert result.rows == []


async def test_seed_rows_are_in_the_books_from_the_start():
    seed = {
        "expense_id": "exp_20260101_aaaaaa",
        "expense_date": "2026-01-01",
        "category_1": "Construction",
        "category_2": "Construction Materials",
        "description": "earlier",
        "vendor": "Someone Else",
        "amount_k_idr": 5,
        "bill_sent": True,
    }
    the_case = case(
        [photo(10, reading(expense=make_expense(amount=7000)))],
        {"rows": [{"amount_k_idr": 5}, {"amount_k_idr": 7}]},
        expenses=[seed],
    )

    _, problems = await run(the_case)

    assert problems == []
