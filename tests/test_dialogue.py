"""A question knows what it waits for, an answer is held to it, and silence is chased.

Three things went wrong in the group because a question was only a sentence:
"ok" was taken as agreeing to a total nobody could read, an answer that could
not be used was met with a reply and then nothing, and a question nobody
answered for half an hour simply vanished, so a late answer was told it had
"already been settled".
"""

from datetime import UTC, datetime

from hari_lari_expense_tracking import matching
from hari_lari_expense_tracking.brief import Intent, Part
from hari_lari_expense_tracking.dialogue import (
    REMIND_AFTER,
    Question,
    Slot,
    misfit,
    owner_due,
    stored_question,
)
from hari_lari_expense_tracking.outcome import stored_plan
from hari_lari_expense_tracking.schema import (
    LOCAL_TZ,
    Action,
    Classification,
    DocumentType,
    MessageKind,
)

from .conftest import (
    GROUP_CHAT_ID,
    OWNER_CHAT_ID,
    SENT_AT,
    FakeClassifier,
    FakeUnderstander,
    make_brief,
    make_expense,
    make_result,
)
from .test_answers import (
    ask_about_an_unreadable_bill,
    asked_whether_two_are_one,
    build,
    rows,
    send,
)

ASKED_AT = datetime.fromtimestamp(SENT_AT, UTC)

# From 14:30, when the fixtures' messages are sent, to 08:05 the next morning.
NEXT_MORNING = (24 * 60) - (14 * 60 + 30) + (8 * 60 + 5)


def latest(stores, message_id: int):
    return [r for r in stores[0]._records() if r.message_id == message_id][-1]


def questions_about(stores, message_id: int):
    return [
        r
        for r in stores[0]._records()
        if r.message_id == message_id and r.action is Action.ASKED_HUMAN
    ]


def two_bills(confidence: float = 0.95):
    return make_result(
        document_type=DocumentType.BILL,
        confidence=confidence,
    ).classification.model_copy(
        update={
            "documents": [
                make_expense(amount=109_000, recipient="Rosce", transfer_txn_id=None),
                make_expense(amount=56_000, recipient="Toko 39", transfer_txn_id=None),
            ]
        }
    )


def an_unreadable_transfer():
    return make_result(
        kind=MessageKind.INCONCLUSIVE,
        document_type=DocumentType.TRANSFER_RECEIPT,
        note="A bank transfer; the beneficiary is cut off.",
        expense=make_expense(amount=500_000.0),
        confidence=0.4,
    )


# --- uE1: what a question records ------------------------------------------ #


async def test_a_question_records_its_slot_attempt_and_when_it_was_asked(
    telegram, settings, stores
):
    await ask_about_an_unreadable_bill(telegram, settings, stores)

    [asked] = questions_about(stores, 7)
    question = stored_question(asked)
    assert question is not None
    assert question.slot is Slot.AMOUNT and question.document == 0
    assert question.attempt == 1
    assert question.asked_at == ASKED_AT, "by the group's clock, not the server's"
    assert "total in IDR" in question.expects


async def test_a_yes_or_no_question_names_the_plan_a_yes_carries_out(
    telegram, settings, stores, monkeypatch
):
    # Message ids 1 and 2 would otherwise pair outright, with nothing asked.
    monkeypatch.setattr(matching, "ADJACENT_MESSAGES", -1)
    await asked_whether_two_are_one(telegram, settings, stores)

    [asked] = questions_about(stores, 2)
    question = stored_question(asked)
    assert question.slot is Slot.CONFIRM
    assert question.plan_id == stored_plan(asked).id
    assert question.transfer_idr == 533_775


# --- uE2: answers held to their slot --------------------------------------- #


async def test_ok_to_a_total_nobody_could_read_is_followed_up_then_parked(
    telegram, settings, stores
):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    first = await send(pipeline, message_id=8, text="ok", reply_to=telegram.last_question_id)

    assert first.action is Action.ASKED_HUMAN, "asked once more"
    assert "could not read a total" in telegram.texts_to(GROUP_CHAT_ID)[-1]
    follow_up = stored_question(latest(stores, 7))
    assert follow_up.attempt == 2
    assert [answer.endswith(": ok") for answer in follow_up.answers] == [True]

    second = await send(pipeline, message_id=9, text="ok", reply_to=telegram.last_question_id)

    assert second.action is Action.PARKED
    assert len(questions_about(stores, 7)) == 2, "no third question"
    assert any("Parked" in text for text in telegram.texts_to(OWNER_CHAT_ID))
    assert rows(settings) == []


async def test_a_good_answer_after_the_follow_up_files_with_the_earlier_one_noted(
    telegram, settings, stores
):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=8, text="ok", reply_to=telegram.last_question_id)

    outcome = await send(pipeline, message_id=9, text="260k", reply_to=telegram.last_question_id)

    assert outcome.action is Action.CREATED_EXPENSE
    [row] = rows(settings)
    assert row["amount_k_idr"] == 260
    assert "260k" in row["comment"] and "earlier:" in row["comment"]


async def test_a_bill_cannot_cost_more_than_the_transfer_that_paid_it(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(an_unreadable_transfer()))
    await send(pipeline, message_id=7, with_photo=True)

    outcome = await send(pipeline, message_id=8, text="900k", reply_to=telegram.last_question_id)

    assert outcome.action is Action.ASKED_HUMAN
    said = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert "500k" in said and "900k" in said
    assert rows(settings) == [], "the transfer's own total is not rewritten to 900k"


async def test_one_total_for_a_photo_of_two_bills_is_a_follow_up(telegram, settings, stores):
    reading = make_result()
    reading = type(reading)(two_bills(confidence=0.4), reading.usage)
    pipeline = build(telegram, settings, stores, FakeClassifier(reading))
    await send(pipeline, message_id=7, with_photo=True)
    assert latest(stores, 7).action is Action.ASKED_HUMAN

    outcome = await send(pipeline, message_id=8, text="120k", reply_to=telegram.last_question_id)

    assert outcome.action is Action.ASKED_HUMAN
    assert "holds 2 bills" in telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert stored_question(latest(stores, 7)).attempt == 2


async def test_a_correction_to_a_filed_receipt_that_cannot_be_used_is_not_a_question(
    telegram, settings, stores
):
    reading = make_result()
    reading = type(reading)(two_bills(), reading.usage)
    pipeline = build(telegram, settings, stores, FakeClassifier(reading))
    await send(pipeline, message_id=7, with_photo=True)
    assert len(rows(settings)) == 2

    outcome = await send(pipeline, message_id=8, text="120k", reply_to=7)

    assert outcome.action is Action.IGNORED
    assert "holds 2 bills" in telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert questions_about(stores, 7) == []
    assert len(rows(settings)) == 2, "the rows stand"


async def test_an_unclear_reply_to_a_filed_receipt_opens_no_question(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=8, text="260k", reply_to=telegram.last_question_id)
    pipeline._understander = FakeUnderstander(
        readings=[make_brief(intent=Intent.UNCLEAR, note="Which part of it is wrong?")]
    )

    outcome = await send(pipeline, message_id=9, text="hmm not quite", reply_to=7)

    assert outcome.action is Action.IGNORED
    assert len(questions_about(stores, 7)) == 1, "only the question before it was filed"
    assert [row["amount_k_idr"] for row in rows(settings)] == [260]


async def test_the_latest_correction_wins_and_the_earlier_figure_stays_on_the_row(
    telegram, settings, stores
):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=8, text="260k", reply_to=telegram.last_question_id)

    await send(pipeline, message_id=9, text="250k", reply_to=7)

    [row] = rows(settings)
    assert row["amount_k_idr"] == 250
    assert "earlier: 260k" in row["comment"]


def _question(slot: Slot, **fields) -> Question:
    return Question(slot=slot, asked_at=ASKED_AT, **fields)


def test_a_list_of_figures_must_cover_the_bills_read_or_stated():
    three = two_bills().model_copy(
        update={"documents": [*two_bills().documents, make_expense(amount=30_000)]}
    )

    wrong = misfit(_question(Slot.AMOUNTS), three, Intent.CORRECTS_THE_READING, None, [1, 2])
    by_caption = misfit(
        _question(Slot.AMOUNTS, declared=4),
        three,
        Intent.CORRECTS_THE_READING,
        None,
        [1, 2, 3, 4],
    )

    assert "You gave 2 figures, but I read 3 bills" in wrong
    assert by_caption == "", "the caption said four, so four figures fit"


def test_a_figure_cannot_stand_in_for_the_bills_a_transfer_waits_for():
    transfer = an_unreadable_transfer().classification

    said = misfit(_question(Slot.BILLS), transfer, Intent.CORRECTS_THE_READING, 200_000)

    assert "bills themselves" in said


def test_not_an_expense_always_fits():
    transfer = an_unreadable_transfer().classification

    assert misfit(_question(Slot.BILLS), transfer, Intent.NOT_AN_EXPENSE, None) == ""


def test_a_division_that_does_not_add_up_says_by_how_much():
    payment = make_result(expense=make_expense(amount=7_000_000.0)).classification
    parts = [Part(amount_idr=4_000_000, what="kitchen"), Part(amount_idr=2_500_000, what="build")]

    said = misfit(_question(Slot.DIVISION), payment, Intent.SPLITS_THE_EXPENSE, None, parts=parts)

    assert "short by 500.000 IDR" in said


def test_a_question_with_no_total_read_accepts_no_ok():
    unreadable = Classification(
        kind=MessageKind.INCONCLUSIVE,
        document_type=DocumentType.BILL,
        confidence=0.4,
        note="faint",
        expense=make_expense(amount=0.0),
    )

    assert misfit(_question(Slot.AMOUNT, document=0), unreadable, Intent.AGREES, None)
    assert misfit(_question(Slot.AMOUNT, document=0), unreadable, Intent.ITS_OWN_EXPENSE, None)
    assert not misfit(
        _question(Slot.AMOUNT, document=0), unreadable, Intent.CORRECTS_THE_READING, 260_000
    )


# --- uE3: a question nobody answers ---------------------------------------- #


def test_the_owner_hears_the_morning_after_the_day_it_was_asked():
    early = datetime(2026, 11, 20, 7, 0, tzinfo=LOCAL_TZ)
    late = datetime(2026, 11, 20, 23, 50, tzinfo=LOCAL_TZ)

    assert owner_due(early) == datetime(2026, 11, 21, 8, 0, tzinfo=LOCAL_TZ)
    assert owner_due(late) == datetime(2026, 11, 21, 8, 0, tzinfo=LOCAL_TZ)


async def test_an_unanswered_question_is_reminded_once(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    minutes = int(REMIND_AFTER.total_seconds() // 60) + 1

    await send(pipeline, message_id=20, text="lunch is here", sent_minutes_later=minutes)

    reminder = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert reminder.startswith("Still waiting on this one, asked at 14:30")
    assert "total in IDR" in reminder
    assert telegram.replies_to[-1] == 7, "under the receipt"
    assert stored_question(latest(stores, 7)).reminder
    assert await stores[0].times_asked(GROUP_CHAT_ID, 7) == 1, "a reminder is not an attempt"

    await send(pipeline, message_id=21, text="anyone?", sent_minutes_later=minutes + 30)

    said = telegram.texts_to(GROUP_CHAT_ID)
    assert sum(text.startswith("Still waiting") for text in said) == 1


async def test_a_reply_to_the_reminder_answers_the_question(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=20, text="lunch is here", sent_minutes_later=31)

    outcome = await send(
        pipeline,
        message_id=21,
        text="260k",
        reply_to=telegram.last_question_id,
        sent_minutes_later=35,
    )

    assert outcome.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [260]


async def test_an_answer_an_hour_late_is_still_the_answer(telegram, settings, stores):
    """It used to be told the question had already been settled."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    outcome = await send(
        pipeline,
        message_id=8,
        text="260k",
        reply_to=telegram.last_question_id,
        sent_minutes_later=60,
    )

    assert outcome.action is Action.CREATED_EXPENSE
    assert not any("already been settled" in t for t in telegram.texts_to(GROUP_CHAT_ID))


async def test_the_next_morning_the_owner_is_told_and_the_receipt_parked(
    telegram, settings, stores
):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    await send(pipeline, message_id=20, text="good morning", sent_minutes_later=NEXT_MORNING)

    assert latest(stores, 7).action is Action.PARKED
    assert await pipeline._open_questions() == []
    [notice] = [t for t in telegram.texts_to(OWNER_CHAT_ID) if t.startswith("Unanswered since")]
    assert "message 7" in notice
    assert any("Nobody has answered this" in t for t in telegram.texts_to(GROUP_CHAT_ID))


async def test_a_parked_receipt_is_reopened_by_a_reply_to_its_question(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    question_bubble = telegram.last_question_id
    await send(pipeline, message_id=20, text="good morning", sent_minutes_later=NEXT_MORNING)

    outcome = await send(
        pipeline,
        message_id=21,
        text="260k",
        reply_to=question_bubble,
        sent_minutes_later=NEXT_MORNING + 5,
    )

    assert outcome.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [260]


async def test_a_parked_receipt_is_reopened_by_a_reply_to_the_photo(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=20, text="good morning", sent_minutes_later=NEXT_MORNING)

    outcome = await send(
        pipeline, message_id=21, text="260k", reply_to=7, sent_minutes_later=NEXT_MORNING + 5
    )

    assert outcome.action is Action.CREATED_EXPENSE


async def test_parking_the_bill_releases_the_transfer_held_for_it(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    pipeline._classify = FakeClassifier(make_result())
    await send(pipeline, message_id=8, with_photo=True, sent_minutes_later=2)
    assert latest(stores, 8).action is Action.HELD
    assert rows(settings) == []

    await send(pipeline, message_id=20, text="good morning", sent_minutes_later=NEXT_MORNING)

    assert latest(stores, 7).action is Action.PARKED
    assert [row["amount_k_idr"] for row in rows(settings)] == [103], "the transfer, on its own"
    assert any("I held this transfer back" in t for t in telegram.texts_to(GROUP_CHAT_ID))


async def test_a_scheduled_tick_chases_with_nobody_writing(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores, sent_days_ago=2)

    await pipeline.tick()

    assert latest(stores, 7).action is Action.PARKED
    assert any(t.startswith("Unanswered since") for t in telegram.texts_to(OWNER_CHAT_ID))
