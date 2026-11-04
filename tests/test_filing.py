"""A document becoming a row, or becoming evidence for one that exists.

These walk the journey the service is built around: a bill arrives, then days
later the transfer receipt that settles it, and the two share one row.
"""

from datetime import date

import pytest

from hari_lari_expense_tracking.categories import Category1, Category2, Category3
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import (
    Action,
    DocumentType,
    MessageKind,
)
from hari_lari_expense_tracking.sheets import telegram_message_url
from hari_lari_expense_tracking.store import JsonlExpenseStore, JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import GROUP_CHAT_ID, FakeClassifier, make_expense, make_result, make_update


@pytest.fixture
def expenses(settings) -> JsonlExpenseStore:
    return JsonlExpenseStore(settings.expenses_path)


def build(telegram, settings, classifier, expenses):
    return ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
        classifier=classifier,
        expenses=expenses,
        recipients=RecipientBook({"Recipient One Example Ab": "Recipient One Example Aa"}),
    )


async def send(pipeline, **kwargs):
    return await pipeline.handle(Update.model_validate(make_update(with_photo=True, **kwargs)))


def result_for(document_type: DocumentType, **expense_overrides):
    if document_type is DocumentType.BILL:
        # A bill carries no transaction reference; only a payment does.
        expense_overrides.setdefault("transfer_txn_id", None)
    base = make_result(expense=make_expense(**expense_overrides))
    return base.__class__(
        classification=base.classification.model_copy(update={"document_type": document_type}),
        usage=base.usage,
    )


# --- a reimbursement, end to end --------------------------------------- #


async def test_a_bill_then_the_transfer_reimbursing_it_make_one_row(telegram, settings, expenses):
    """The first real case the service was given, which it got wrong.

    A handwritten fruit bill from TRIGUNA BUAH dated 3 November, then a BCA
    transfer of the same 269,000 to NI WAYAN EXAMPLE on the 4th, who had bought
    the fruit. Two names, one expense. It filed two rows.
    """
    pipeline = build(
        telegram,
        settings,
        FakeClassifier(
            result_for(
                DocumentType.BILL,
                recipient="TRIGUNA BUAH",
                document_date="2026-11-03",
                amount=269_000.0,
                description="mixed fruit",
            )
        ),
        expenses,
    )
    bill = await send(pipeline, message_id=100)

    pipeline._classify = FakeClassifier(
        result_for(
            DocumentType.TRANSFER_RECEIPT,
            recipient="NI WAYAN EXAMPLE",
            document_date="2026-11-04",
            amount=269_000.0,
            description="fruits",
            transfer_txn_id="20261104CENAIDJA51023992027",
        )
    )
    transfer = await send(pipeline, message_id=101)

    assert bill.action is Action.CREATED_EXPENSE
    assert transfer.action is Action.ENRICHED_EXPENSE

    rows = await expenses.load_expenses()
    assert len(rows) == 1
    row = rows[0]
    assert row.vendor == "TRIGUNA BUAH", "the bill says who sold the fruit"
    assert row.reimbursed_to == "NI WAYAN EXAMPLE", "the transfer says who was paid back"
    assert row.amount_k_idr == 269
    assert row.bill_sent and row.transfer_sent
    # The expense date is the bank outflow, which only the transfer knows.
    assert row.expense_date == date(2026, 11, 4)
    assert row.transfer_txn_id == "20261104CENAIDJA51023992027"


async def test_paying_a_supplier_directly_leaves_reimbursed_to_empty(telegram, settings, expenses):
    """Most expenses are not reimbursements, so the column must stay quiet."""
    pipeline = build(
        telegram,
        settings,
        FakeClassifier(result_for(DocumentType.TRANSFER_RECEIPT, recipient="Tokopedia")),
        expenses,
    )

    await send(pipeline, message_id=100)

    rows = await expenses.load_expenses()
    assert rows[0].vendor == "Tokopedia"
    assert rows[0].reimbursed_to == ""


async def test_one_transfer_for_three_bills_adds_no_sixth_row(telegram, settings, expenses):
    """The overstatement risk: five photos, one payment, and no extra expense."""
    pipeline = build(telegram, settings, FakeClassifier(), expenses)
    for n, amount in enumerate((269_000.0, 150_000.0, 80_000.0), start=1):
        pipeline._classify = FakeClassifier(
            result_for(DocumentType.BILL, amount=amount, recipient=f"Shop {n}")
        )
        await send(pipeline, message_id=100 + n)

    pipeline._classify = FakeClassifier(
        result_for(
            DocumentType.TRANSFER_RECEIPT,
            amount=499_000.0,
            recipient="NI WAYAN EXAMPLE",
            transfer_txn_id="TRX-BATCH",
        )
    )
    outcome = await send(pipeline, message_id=200)

    assert outcome.action is Action.SETTLED_MANY
    rows = await expenses.load_expenses()
    assert len(rows) == 3, "no row for the transfer itself"
    assert all(row.transfer_sent for row in rows)
    assert sum(row.amount_k_idr for row in rows) == 499, "and the total is unchanged"
    assert all("settled together" in row.comment for row in rows)


async def test_the_detail_category_is_recorded_when_the_bill_gives_one(
    telegram, settings, expenses
):
    pipeline = build(
        telegram,
        settings,
        FakeClassifier(
            result_for(
                DocumentType.BILL,
                category_1=Category1.OPERATIONS,
                category_2=Category2.SUPPLIES,
                category_3=Category3.BAR_DRINKS,
                description="coffee beans",
            )
        ),
        expenses,
    )

    await send(pipeline)

    assert (await expenses.load_expenses())[0].category_3 is Category3.BAR_DRINKS


# --- a new expense ------------------------------------------------------ #


async def test_a_receipt_with_nothing_on_file_creates_a_row(telegram, settings, expenses):
    pipeline = build(telegram, settings, FakeClassifier(), expenses)

    outcome = await send(pipeline, message_id=100)

    assert outcome.action is Action.CREATED_EXPENSE
    rows = await expenses.load_expenses()
    assert len(rows) == 1
    assert rows[0].vendor == "I Wayan Test"
    assert rows[0].transfer_sent and not rows[0].bill_sent


async def test_the_amount_is_rounded_up_to_the_next_thousand(telegram, settings, expenses):
    classifier = FakeClassifier(result_for(DocumentType.TRANSFER_RECEIPT, amount=102_500.0))
    pipeline = build(telegram, settings, classifier, expenses)

    await send(pipeline)

    row = (await expenses.load_expenses())[0]
    assert row.amount_k_idr == 103, "102,500 rupiah is 103k, not 102k"


async def test_the_row_links_back_to_the_telegram_message(telegram, settings, expenses):
    pipeline = build(telegram, settings, FakeClassifier(), expenses)

    await send(pipeline, message_id=4242)

    row = (await expenses.load_expenses())[0]
    assert row.transfer_photo_url == telegram_message_url(GROUP_CHAT_ID, 4242)
    assert row.bill_photo_url is None, "a receipt is not a bill"


# --- the bill and the receipt sharing a row ---------------------------- #


async def test_a_bill_then_its_receipt_make_one_row_not_two(telegram, settings, expenses):
    pipeline = build(telegram, settings, FakeClassifier(result_for(DocumentType.BILL)), expenses)
    first = await send(pipeline, message_id=100)

    pipeline._classify = FakeClassifier(
        result_for(DocumentType.TRANSFER_RECEIPT, transfer_txn_id="TRX-NEW")
    )
    second = await send(pipeline, message_id=101)

    assert first.action is Action.CREATED_EXPENSE
    assert second.action is Action.ENRICHED_EXPENSE
    rows = await expenses.load_expenses()
    assert len(rows) == 1, "the receipt must not open a second expense"
    assert rows[0].bill_sent and rows[0].transfer_sent
    assert rows[0].bill_photo_url is not None
    assert rows[0].transfer_photo_url is not None
    assert rows[0].transfer_txn_id == "TRX-NEW"


async def test_the_bills_own_figures_survive_the_receipt(telegram, settings, expenses):
    """Overwriting a bill's total with a transfer amount would rewrite history."""
    pipeline = build(
        telegram,
        settings,
        FakeClassifier(result_for(DocumentType.BILL, description="cement and sand")),
        expenses,
    )
    await send(pipeline, message_id=100)

    pipeline._classify = FakeClassifier(
        result_for(
            DocumentType.TRANSFER_RECEIPT,
            description="transfer to Wayan",
            transfer_txn_id="TRX-NEW",
        )
    )
    await send(pipeline, message_id=101)

    assert (await expenses.load_expenses())[0].description == "cement and sand"


# --- the same payment twice -------------------------------------------- #


async def test_the_same_receipt_twice_does_not_create_a_second_expense(
    telegram, settings, expenses
):
    """Two different messages carrying the same transfer, as happens in the group."""
    classifier = FakeClassifier(result_for(DocumentType.TRANSFER_RECEIPT, transfer_txn_id="TRX-7"))
    pipeline = build(telegram, settings, classifier, expenses)

    first = await send(pipeline, message_id=100)
    second = await send(pipeline, message_id=101)

    assert first.action is Action.CREATED_EXPENSE
    assert second.action is Action.DUPLICATE_EXPENSE
    assert "already recorded" in second.detail
    assert len(await expenses.load_expenses()) == 1


# --- the cases that go to a person ------------------------------------- #


async def test_an_ambiguous_second_receipt_asks_and_writes_nothing(telegram, settings, expenses):
    pipeline = build(telegram, settings, FakeClassifier(result_for(DocumentType.BILL)), expenses)
    await send(pipeline, message_id=100)

    # Same recipient, amount and date, but a bill again rather than a receipt.
    pipeline._classify = FakeClassifier(result_for(DocumentType.BILL))
    outcome = await send(pipeline, message_id=101)

    assert outcome.action is Action.ASKED_HUMAN
    assert len(await expenses.load_expenses()) == 1, "nothing is written while we ask"


async def test_the_question_lists_what_is_already_on_file(telegram, settings, expenses):
    pipeline = build(telegram, settings, FakeClassifier(result_for(DocumentType.BILL)), expenses)
    await send(pipeline, message_id=100)
    pipeline._classify = FakeClassifier(result_for(DocumentType.BILL))

    await send(pipeline, message_id=101)

    _, text = telegram.sent[-1]
    assert "Already on file:" in text
    assert "103 k IDR" in text
    assert "bill only" in text


async def test_a_photo_that_is_not_an_expense_writes_no_row(telegram, settings, expenses):
    classifier = FakeClassifier(make_result(kind=MessageKind.NOT_EXPENSE))
    pipeline = build(telegram, settings, classifier, expenses)

    outcome = await send(pipeline)

    assert outcome.action is Action.IGNORED
    assert await expenses.load_expenses() == []


# --- the evidence link ------------------------------------------------- #


def test_a_supergroup_message_gets_a_members_only_permalink():
    assert telegram_message_url(-1002223334445, 77) == "https://t.me/c/2223334445/77"


def test_a_plain_chat_has_no_permalink():
    assert telegram_message_url(555, 77) is None
