"""A question is asked at most twice, and an answer never raises its own question again.

Three loops came out of the same evening in the group: an answered question
re-entering the gate that raised it, the replay of the other open questions
asking afresh, and a receipt asked about for as long as people kept answering.
"""

from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.reporting import MAX_QUESTIONS
from hari_lari_expense_tracking.schema import Action, DocumentType, MessageKind
from hari_lari_expense_tracking.telegram import Update

from .conftest import (
    GROUP_CHAT_ID,
    OWNER_CHAT_ID,
    FakeClassifier,
    FakeUnderstander,
    make_expense,
    make_result,
    make_update,
)

SENTENCE = "that one was the Restoware knife for 260k"


def build(telegram, settings, stores, classifier) -> ExpensePipeline:
    messages, expenses = stores
    return ExpensePipeline(
        telegram=telegram,
        message_log=messages,
        settings=settings,
        classifier=classifier,
        expenses=expenses,
        understander=FakeUnderstander(),
    )


async def send(pipeline, **kwargs):
    return await pipeline.handle(Update.model_validate(make_update(**kwargs)))


def unreadable_bill():
    return make_result(
        kind=MessageKind.INCONCLUSIVE,
        document_type=DocumentType.BILL,
        note="A seller's invoice marked Lunas; the total is faint.",
        expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
        confidence=0.4,
    )


def a_payment_covering_two_kinds():
    """Held for a person on its confidence: the flag on its own no longer asks."""
    return make_result(
        covers_several=True,
        confidence=0.5,
        expense=make_expense(
            amount=1_000_000.0, recipient="Bali Buda", description="SIM card and groceries"
        ),
        note="One transfer that seems to cover two kinds of expense.",
    )


def asks_for(records, receipt: int) -> int:
    return sum(1 for r in records if r.action is Action.ASKED_HUMAN and r.message_id == receipt)


async def test_an_answered_question_is_not_raised_again_by_its_own_gate(telegram, settings, stores):
    """One payment covering two kinds of expense, and the person has said what it is."""
    pipeline = build(telegram, settings, stores, FakeClassifier(a_payment_covering_two_kinds()))
    first = await send(pipeline, message_id=7, with_photo=True)
    assert first.action is Action.ASKED_HUMAN

    outcome = await send(pipeline, message_id=8, text="1000k", reply_to=telegram.last_question_id)

    assert outcome.action is Action.CREATED_EXPENSE, outcome.detail
    assert asks_for(stores[0]._records(), 7) == 1


async def test_replaying_the_other_open_questions_never_asks(telegram, settings, stores):
    """Answering one question re-runs the rest, which may settle them but not ask."""
    pipeline = build(telegram, settings, stores, FakeClassifier(a_payment_covering_two_kinds()))
    await send(pipeline, message_id=2, with_photo=True)

    pipeline._classify = FakeClassifier(unreadable_bill())
    await send(pipeline, message_id=3, with_photo=True)
    bill_question = telegram.last_question_id

    outcome = await send(pipeline, message_id=4, text="260k", reply_to=bill_question)

    assert outcome.action is Action.CREATED_EXPENSE
    records = stores[0]._records()
    assert asks_for(records, 2) == 1, "the payment's question was not put a second time"
    assert not [r for r in records if r.action is Action.PARKED]


async def test_a_replay_does_not_file_a_receipt_nobody_has_agreed_to(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(a_payment_covering_two_kinds()))
    await send(pipeline, message_id=2, with_photo=True)
    pipeline._classify = FakeClassifier(unreadable_bill())
    await send(pipeline, message_id=3, with_photo=True)

    await send(pipeline, message_id=4, text="260k", reply_to=telegram.last_question_id)

    expenses = await stores[1].load_expenses()
    assert [row.amount_k_idr for row in expenses] == [260], "only the bill that was answered"


async def test_a_receipt_asked_about_twice_is_parked_and_the_owner_told(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(unreadable_bill()))
    await send(pipeline, message_id=7, with_photo=True)

    # Each correction is one the re-reading rejects, so the question is put again.
    pipeline._classify = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, expense=None, note="That does not fit.")
    )
    second = await send(pipeline, message_id=8, text=SENTENCE, reply_to=telegram.last_question_id)
    assert second.action is Action.ASKED_HUMAN
    assert asks_for(stores[0]._records(), 7) == MAX_QUESTIONS

    third = await send(pipeline, message_id=9, text=SENTENCE, reply_to=telegram.last_question_id)

    assert third.action is Action.PARKED, third.detail
    records = stores[0]._records()
    assert asks_for(records, 7) == MAX_QUESTIONS, "no third question"
    assert await stores[0].open_questions(since=records[0].received_at) == []
    assert any("Parked" in text for text in telegram.texts_to(OWNER_CHAT_ID))
    assert any("leaving it out of the books" in text for text in telegram.texts_to(GROUP_CHAT_ID))
    assert await stores[1].load_expenses() == []
