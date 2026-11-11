"""Asking a question that can be answered without opening the sheet.

A batch arrives over a minute or two, so the bill nobody could read is already
in the log by the time its transfer turns up. The two facts belong together:
the shortfall on the transfer and the unreadable bill are almost always the
same missing number, and a question that mentions both can be answered with
one figure.
"""

from datetime import UTC, datetime, timedelta

import pytest

from hari_lari_expense_tracking.answers import QUESTION_MEMORY
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import Action
from hari_lari_expense_tracking.store import (
    JsonlExpenseStore,
    JsonlMessageLog,
    MessageRecord,
    is_recent_question,
)
from hari_lari_expense_tracking.telegram import Update

from .conftest import GROUP_CHAT_ID, make_update


def question_record(
    *, minutes_ago: float, detail: str, message_id: int = 7, **overrides
) -> MessageRecord:
    return MessageRecord(
        chat_id=GROUP_CHAT_ID,
        message_id=message_id,
        received_at=datetime.now(UTC) - timedelta(minutes=minutes_ago),
        action=Action.ASKED_HUMAN,
        detail=detail,
        **overrides,
    )


def test_a_pending_photo_is_described_by_what_it_was():
    """ "confidence 0.58 is below 0.75" identifies nothing to a person."""
    record = question_record(
        minutes_ago=1,
        detail="confidence 0.58 is below 0.75",
        classification={"note": "A seller-issued invoice marked Lunas; the total is faint."},
    )

    assert record.summary == "A seller-issued invoice marked Lunas; the total is faint."


def test_a_pending_photo_with_no_reading_falls_back_to_the_reason():
    record = question_record(minutes_ago=1, detail="the classifier could not decide")

    assert record.summary == "the classifier could not decide"


def test_a_question_that_never_became_a_row_is_open():
    record = question_record(minutes_ago=1, detail="could not read the total")

    assert record.is_open_question


def test_a_question_that_did_become_a_row_is_closed():
    record = question_record(minutes_ago=1, detail="asked", expense_id="exp_20261104_abc123")

    assert not record.is_open_question


def test_an_old_question_is_not_offered_as_the_explanation():
    """A question from this morning is not the gap in tonight's batch."""
    stale = question_record(minutes_ago=QUESTION_MEMORY.total_seconds() / 60 + 5, detail="x")
    since = datetime.now(UTC) - QUESTION_MEMORY

    assert not is_recent_question(stale, since)


def test_other_actions_are_not_questions():
    record = question_record(minutes_ago=1, detail="filed")
    filed = record.model_copy(update={"action": Action.CREATED_EXPENSE})

    assert not filed.is_open_question


async def test_the_log_reads_back_only_the_recent_open_questions(tmp_path):
    log = JsonlMessageLog(tmp_path / "log.jsonl")
    await log.record(question_record(minutes_ago=2, detail="could not read the total"))
    await log.record(
        question_record(minutes_ago=2, detail="filed", message_id=8).model_copy(
            update={"action": Action.CREATED_EXPENSE}
        )
    )
    await log.record(question_record(minutes_ago=90, detail="this morning", message_id=9))

    open_now = await log.open_questions(datetime.now(UTC) - QUESTION_MEMORY)

    assert [record.detail for record in open_now] == ["could not read the total"]


@pytest.fixture
def pipeline(settings, tmp_path) -> ExpensePipeline:
    """A pipeline whose stores are files, so nothing reaches the spreadsheet."""
    return ExpensePipeline(
        telegram=None,
        message_log=JsonlMessageLog(tmp_path / "log.jsonl"),
        settings=settings,
        expenses=JsonlExpenseStore(tmp_path / "expenses.jsonl"),
    )


async def test_the_photo_being_asked_about_is_not_quoted_back_at_itself(pipeline):
    """Otherwise the question offers itself as its own explanation."""
    await pipeline._log.record(question_record(minutes_ago=1, detail="could not read the total"))
    message = Update.model_validate(make_update(message_id=7)).message

    pending = await pipeline._recent_questions(message)

    assert pending == []


def test_the_shortfall_question_asks_for_the_one_number_that_settles_it():
    from hari_lari_expense_tracking.matching import Match, MatchKind
    from hari_lari_expense_tracking.reporting import _what_to_reply
    from hari_lari_expense_tracking.schema import Classification, DocumentType, MessageKind

    verdict = Classification(
        kind=MessageKind.INCONCLUSIVE,
        document_type=DocumentType.NONE,
        confidence=0.0,
        note="unreadable",
        expense=None,
    )
    shortfall = Match(MatchKind.ASK, "258 k unaccounted for", missing_k=258)

    reply = _what_to_reply(verdict, shortfall)

    assert "total of the missing bill" in reply
    assert "258 k" in reply, "the figure is the hint that makes it answerable"


async def test_an_earlier_unreadable_photo_is_offered_with_the_later_question(pipeline):
    await pipeline._log.record(question_record(minutes_ago=1, detail="could not read the total"))
    message = Update.model_validate(make_update(message_id=9)).message

    pending = await pipeline._recent_questions(message)

    assert [record.detail for record in pending] == ["could not read the total"]
