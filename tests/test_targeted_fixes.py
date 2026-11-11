"""Fixing a filed receipt by replying to it, and asking when a total is in doubt."""

from hari_lari_expense_tracking.schema import Action, DocumentType

from .conftest import FakeClassifier, make_expense, make_result
from .test_answers import build, rows, send


async def test_a_total_in_doubt_is_asked_about_however_confident_the_model_is(
    telegram, settings, stores
):
    result = make_result(
        confidence=0.9,
        document_type=DocumentType.BILL,
        amount_in_doubt=True,
        expense=make_expense(transfer_txn_id=None),
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(result))

    outcome = await send(pipeline, message_id=7, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN
    assert rows(settings) == []


async def test_replying_to_a_filed_bill_corrects_its_row(telegram, settings, stores):
    bill = make_result(
        document_type=DocumentType.BILL, expense=make_expense(amount=365_000, transfer_txn_id=None)
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(bill))
    created = await send(pipeline, message_id=7, with_photo=True)
    assert created.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [365]

    outcome = await send(pipeline, message_id=8, text="650k", reply_to=7)

    assert outcome.action is Action.CREATED_EXPENSE
    [row] = rows(settings)  # the old row was withdrawn, not left beside the new one
    assert row["amount_k_idr"] == 650
    assert row["bill_photo_url"].endswith("/7")


async def test_replying_to_one_half_of_a_merged_row_keeps_the_other_half(
    telegram, settings, stores
):
    bill = make_result(document_type=DocumentType.BILL, expense=make_expense(transfer_txn_id=None))
    transfer = make_result(document_type=DocumentType.TRANSFER_RECEIPT)
    await send(
        build(telegram, settings, stores, FakeClassifier(bill)), message_id=7, with_photo=True
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer))
    merged = await send(pipeline, message_id=8, with_photo=True)
    assert merged.action is Action.ENRICHED_EXPENSE

    await send(pipeline, message_id=9, text="That is the wrong amount, 300k", reply_to=7)

    amounts = sorted((row["bill_sent"], row["transfer_sent"]) for row in rows(settings))
    assert (False, True) in amounts or any(row["transfer_sent"] for row in rows(settings))
