"""Deciding what a document does, and then doing it.

Each document is planned before anything is written: create a row, merge into
one, settle bills, or hold a transfer until its bills are in. The plan is kept
in the log, so a question's yes carries out exactly what was proposed, and a
held transfer can be replayed for nothing once the books have moved.
"""

from datetime import UTC, datetime

import pytest

from hari_lari_expense_tracking import matching
from hari_lari_expense_tracking.brief import Relation, SpeechAct
from hari_lari_expense_tracking.schema import Action, DocumentType, MessageKind
from hari_lari_expense_tracking.store import MemoryMessageLog, MessageRecord

from .conftest import (
    GROUP_CHAT_ID,
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)
from .test_answers import asked_whether_two_are_one, build, rows, send
from .test_caption_routing import logged


@pytest.fixture(autouse=True)
def _no_adjacency(monkeypatch):
    """Adjacent messages pair outright, which would decide these before any plan."""
    monkeypatch.setattr(matching, "ADJACENT_MESSAGES", -1)


def a_bill(amount: int, vendor: str) -> object:
    return make_result(
        document_type=DocumentType.BILL,
        expense=make_expense(amount=amount, recipient=vendor, transfer_txn_id=None),
    )


def a_transfer(amount: int, txn: str = "TRF-1") -> object:
    return make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(amount=amount, recipient="PUTRA NOMINAL", transfer_txn_id=txn),
    )


def listing(*bills: tuple[int, str]):
    """How the model reads "300k Zen, 150k Warung Wayan" under a transfer."""
    return make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        relation=Relation.REIMBURSES_THESE,
        items=[item(amount, vendor=vendor) for amount, vendor in bills],
    )


async def file_bills(pipeline, bills: list[tuple[int, str]], first_id: int = 1) -> None:
    for message_id, (amount, vendor) in enumerate(bills, start=first_id):
        pipeline._classify = FakeClassifier(a_bill(amount, vendor))
        await send(pipeline, message_id=message_id, with_photo=True)


def entry_for(settings, message_id: int) -> dict:
    return [entry for entry in logged(settings) if entry["message_id"] == message_id][-1]


async def held(pipeline) -> set[int]:
    return {record.message_id for record in await pipeline._log.held()}


# The plan, kept with the question.


async def test_a_question_keeps_the_plan_it_proposed(telegram, settings, stores):
    await asked_whether_two_are_one(telegram, settings, stores)

    asked = entry_for(settings, 2)
    assert asked["plan"]["status"] == "ask"
    assert [step["kind"] for step in asked["plan"]["steps"]] == ["merge"]
    assert asked["trace"]["plan"]["id"] == asked["plan"]["id"], "and the trace says which"


async def test_ok_carries_out_the_plan_rather_than_matching_again(telegram, settings, stores):
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)

    outcome = await send(pipeline, message_id=3, text="ok", reply_to=telegram.last_question_id)

    assert outcome.action is Action.ENRICHED_EXPENSE
    steps = {step["step"]: step for step in entry_for(settings, 2)["trace"]["steps"]}
    assert steps["resume"]["result"] == "carried out what the question proposed"
    assert "match" not in steps, "nothing was matched a second time"


async def test_a_plan_whose_row_has_gone_is_made_afresh(telegram, settings, stores):
    """The row it meant to merge into was deleted while the question waited."""
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)
    _, expenses = stores
    [bill] = await expenses.load_expenses()
    await expenses.delete_expense(bill)

    outcome = await send(pipeline, message_id=3, text="ok", reply_to=telegram.last_question_id)

    assert outcome.action is Action.CREATED_EXPENSE, "filed on its own, not merged into nothing"
    [row] = rows(settings)
    assert row["transfer_sent"] and not row["bill_sent"]
    steps = {step["step"]: step for step in entry_for(settings, 2)["trace"]["steps"]}
    assert steps["resume"]["result"] == "planned again"


# A caption listing the bills a transfer pays.

FIVE_BILLS = [
    (100_000, "ALPHA MART"),
    (200_000, "BETA JAYA"),
    (300_000, "ZEN KITCHEN"),
    (150_000, "WARUNG WAYAN"),
    (150_000, "OMEGA TOKO"),
]


async def test_without_a_list_many_sets_of_bills_make_a_question(telegram, settings, stores):
    """The control: 450k is 300 + 150 twice over, or 100 + 200 + 150 twice over."""
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))
    await file_bills(pipeline, FIVE_BILLS)
    pipeline._classify = FakeClassifier(a_transfer(450_000))

    outcome = await send(pipeline, message_id=9, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN


async def test_a_caption_listing_the_bills_chooses_them(telegram, settings, stores):
    """#197, "260k Restoware, 99k toko 39, …": the caption says which bills."""
    understander = FakeUnderstander(
        captions=[listing((300_000, "Zen Kitchen"), (150_000, "Warung Wayan"))]
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()), understander)
    await file_bills(pipeline, FIVE_BILLS)
    pipeline._classify = FakeClassifier(a_transfer(450_000))

    outcome = await send(
        pipeline, message_id=9, with_photo=True, caption="300k Zen, 150k Warung Wayan"
    )

    assert outcome.action is Action.SETTLED_MANY
    settled = {row["vendor"] for row in rows(settings) if row["transfer_sent"]}
    assert settled == {"ZEN KITCHEN", "WARUNG WAYAN"}, "the 150k it named, not the other one"
    assert len(rows(settings)) == 5, "and no row for the transfer"


async def test_a_transfer_whose_listed_bills_are_not_in_yet_is_held(telegram, settings, stores):
    understander = FakeUnderstander(captions=[listing((300_000, "Zen"), (200_000, "Beta"))])
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()), understander)
    await file_bills(pipeline, [(300_000, "ZEN KITCHEN")])
    said_before = len(telegram.sent)
    pipeline._classify = FakeClassifier(a_transfer(500_000))

    outcome = await send(pipeline, message_id=3, with_photo=True, caption="300k Zen, 200k Beta")

    assert outcome.action is Action.HELD
    assert len(rows(settings)) == 1, "not filed on its own"
    assert len(telegram.sent) == said_before, "and held without a word"
    assert await held(pipeline) == {3}

    pipeline._classify = FakeClassifier(a_bill(200_000, "BETA JAYA"))
    await send(pipeline, message_id=4, with_photo=True, sent_minutes_later=10)

    assert all(row["transfer_sent"] for row in rows(settings)), "both bills settled once in"
    assert len(rows(settings)) == 2
    assert await held(pipeline) == set()


async def test_a_hold_that_runs_out_becomes_a_question(telegram, settings, stores):
    """Half an hour by the group's clock, checked when the next message comes."""
    understander = FakeUnderstander(captions=[listing((300_000, "Zen"), (200_000, "Beta"))])
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()), understander)
    await file_bills(pipeline, [(300_000, "ZEN KITCHEN")])
    pipeline._classify = FakeClassifier(a_transfer(500_000))
    await send(pipeline, message_id=3, with_photo=True, caption="300k Zen, 200k Beta")

    pipeline._classify = FakeClassifier(a_bill(45_000, "WARUNG LAIN"))
    await send(pipeline, message_id=4, with_photo=True, sent_minutes_later=31)

    assert await held(pipeline) == set()
    question = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert "1 of them is still not on file after 30 minutes: 200k (Beta)" in question
    assert "Send the missing bills" in question
    assert telegram.replies_to[-1] == 3, "asked under the transfer"

    # The missing bill, sent in answer, settles it with nobody saying so.
    pipeline._classify = FakeClassifier(a_bill(200_000, "BETA JAYA"))
    await send(pipeline, message_id=5, with_photo=True, sent_minutes_later=40)

    settled = {row["vendor"] for row in rows(settings) if row["transfer_sent"]}
    assert settled == {"ZEN KITCHEN", "BETA JAYA"}
    assert 3 not in {question.message_id for question in await pipeline._open_questions()}


# A transfer held while a bill it may pay is asked about.

UNREADABLE_BILL = make_result(
    kind=MessageKind.INCONCLUSIVE,
    document_type=DocumentType.BILL,
    note="A seller's invoice marked Lunas; the total is faint.",
    expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
    confidence=0.4,
)


async def test_a_held_transfer_its_bill_did_not_need_is_filed_and_said_so(
    telegram, settings, stores
):
    """#127: the bill turned out to be paid by another transfer, so this one stands alone."""
    pipeline = build(telegram, settings, stores, FakeClassifier(UNREADABLE_BILL))
    await send(pipeline, message_id=7, with_photo=True)
    bill_question = telegram.last_question_id
    pipeline._classify = FakeClassifier(a_transfer(143_000))
    assert (await send(pipeline, message_id=10, with_photo=True)).action is Action.HELD

    await send(pipeline, message_id=11, text="50000", reply_to=bill_question)

    transfer = next(row for row in rows(settings) if row["amount_k_idr"] == 143)
    assert transfer["transfer_sent"] and not transfer["bill_sent"], "filed as its own expense"
    told = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert told.startswith("I held this transfer back while the bill it might have paid")
    assert telegram.replies_to[-1] == 10, "under the transfer it is about"
    assert await held(pipeline) == set()


# The log's own record of what is held.


def a_record(message_id: int, action: Action, at: int) -> MessageRecord:
    return MessageRecord(
        chat_id=GROUP_CHAT_ID,
        message_id=message_id,
        received_at=datetime.fromtimestamp(at, UTC),
        sender="@ray",
        has_photo=True,
        body="",
        action=action,
        detail="",
    )


async def test_held_is_the_latest_word_on_each_transfer():
    log = MemoryMessageLog()
    await log.record(a_record(1, Action.HELD, 100))
    await log.record(a_record(1, Action.SETTLED_MANY, 200))
    await log.record(a_record(2, Action.HELD, 300))

    assert [record.message_id for record in await log.held()] == [2]
