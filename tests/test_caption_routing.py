"""Where a message goes once it has been read.

A photo is always documents, whatever its caption says; a caption can only
add to that, by naming a receipt still waiting that this photo may settle, or a
transfer held for it.
Typed text goes to the answers when it is one, and is let go when the model
is sure it is people talking to each other.
"""

import json

from hari_lari_expense_tracking.brief import Intent, Relation, SpeechAct
from hari_lari_expense_tracking.schema import Action, DocumentType, MessageKind

from .conftest import (
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)
from .test_answers import build, rows, send

FRUITS_TRANSFER = make_result(
    expense=make_expense(amount=143_000, recipient="NI WAYAN EXAMPLE", transfer_txn_id="TRX-268")
)
UNREADABLE_BILL = make_result(
    kind=MessageKind.INCONCLUSIVE,
    document_type=DocumentType.BILL,
    note="A seller's invoice marked Lunas; the total is faint.",
    expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
    confidence=0.4,
)


def fruits_bill(amount: float) -> object:
    return make_result(
        document_type=DocumentType.BILL,
        expense=make_expense(amount=amount, recipient="Triguna Buah", transfer_txn_id=None),
    )


def logged(settings) -> list[dict]:
    path = settings.data_dir / "log.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def a_transfer_held_for_a_waiting_bill(telegram, settings, stores, understander):
    """#268: the fruits transfer, held back because an unread bill might be what it paid."""
    pipeline = build(telegram, settings, stores, FakeClassifier(UNREADABLE_BILL), understander)
    assert (await send(pipeline, message_id=7, with_photo=True)).action is Action.ASKED_HUMAN
    pipeline._classify = FakeClassifier(FRUITS_TRANSFER)
    assert (await send(pipeline, message_id=10, with_photo=True)).action is Action.HELD
    return pipeline


def names_the_transfer(**changes):
    return make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        about=10,
        relation=Relation.SETTLES_PREVIOUS,
        **changes,
    )


async def waiting_on(pipeline) -> set[int]:
    return {question.message_id for question in await pipeline._open_questions()}


async def held(pipeline) -> set[int]:
    return {record.message_id for record in await pipeline._log.held()}


async def test_a_caption_naming_a_held_transfer_lets_the_bill_settle_it(telegram, settings, stores):
    """#269, "143k, 9 Nov, Bill for fruits transfer".

    The bill was filed and the transfer it named stayed a question, so the two
    halves of one expense sat apart until someone answered by hand. Now the
    transfer is held, and settles the moment its bill is filed.
    """
    understander = FakeUnderstander(captions=[names_the_transfer(items=[item(143_000, "fruits")])])
    pipeline = await a_transfer_held_for_a_waiting_bill(telegram, settings, stores, understander)
    asked_before = len(telegram.sent)
    pipeline._classify = FakeClassifier(fruits_bill(143_000))

    outcome = await send(
        pipeline, message_id=11, with_photo=True, caption="143k, Bill for fruits transfer"
    )

    assert outcome.action is Action.CREATED_EXPENSE, "the photo is filed as documents first"
    [row] = rows(settings)
    assert row["amount_k_idr"] == 143
    assert row["bill_sent"] and row["transfer_sent"], "and the transfer it named settles it"
    assert row["transfer_photo_url"].endswith("/10")
    assert 10 not in await held(pipeline)
    assert 7 in await waiting_on(pipeline), "the unread bill is still a question of its own"
    assert telegram.sent[asked_before:] == [], "filed quietly, as a filing always is"


async def test_a_caption_naming_a_transfer_it_does_not_settle_changes_nothing_else(
    telegram, settings, stores
):
    """The held transfer stays held, and nothing is said or asked.

    And the caption's figure belongs to this photo, so the transfer keeps its
    own 143k rather than being rewritten to match.
    """
    understander = FakeUnderstander(captions=[names_the_transfer(items=[item(50_000)])])
    pipeline = await a_transfer_held_for_a_waiting_bill(telegram, settings, stores, understander)
    asked_before = len(telegram.sent)
    pipeline._classify = FakeClassifier(fruits_bill(50_000))

    outcome = await send(pipeline, message_id=11, with_photo=True, caption="50k, bill for fruits")

    assert outcome.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [50]
    assert 10 in await held(pipeline), "the transfer is still held for the unread bill"
    assert telegram.sent[asked_before:] == []


async def test_an_expense_command_is_never_taken_for_an_answer(telegram, settings, stores):
    """However much it looks like one: the command files what it says."""
    understander = FakeUnderstander(
        make_brief(intent=Intent.CORRECTS_THE_READING, about=7, items=[item(260_000)])
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(UNREADABLE_BILL), understander)
    await send(pipeline, message_id=7, with_photo=True)
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(amount=260_000, recipient="Warung", transfer_txn_id=None),
        )
    )

    outcome = await send(pipeline, message_id=8, text="/expense 260k lunch")

    assert outcome.action is Action.CREATED_EXPENSE
    assert 7 in await waiting_on(pipeline), "the bill's question is untouched"


async def test_chatter_the_model_is_sure_of_is_left_alone_while_a_question_waits(
    telegram, settings, stores
):
    understander = FakeUnderstander(
        make_brief(speech_act=SpeechAct.CHATTER, intent=None, confidence=0.95, note="Logistics.")
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(UNREADABLE_BILL), understander)
    await send(pipeline, message_id=7, with_photo=True)
    said_before = len(telegram.sent)

    outcome = await send(pipeline, message_id=8, text="who has the 7 bags of ice?")

    assert outcome.action is Action.IGNORED
    assert outcome.detail == "chatter: Logistics."
    assert len(telegram.sent) == said_before, "and nothing was said"
    assert 7 in await waiting_on(pipeline)


async def test_reading_a_caption_is_charged_to_its_photo(telegram, settings, stores):
    """The caption's reading and the photo's are one message's cost."""
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    await send(pipeline, message_id=1, with_photo=True, caption="Building materials")

    [filed] = [entry for entry in logged(settings) if entry["message_id"] == 1]
    # 1,700 tokens for the photo and 600 for the caption.
    assert filed["input_tokens"] == 2_300
    assert filed["output_tokens"] == 540
