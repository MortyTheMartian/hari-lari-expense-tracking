"""Marketplace order screenshots are bills, one per seller order.

The case this was written for: four Shopee screenshots holding six seller
orders, then one BCA transfer of exactly their total. Each order is a bill with
its own seller and category, and the transfer settles all six.
"""

import json

import pytest
from pydantic import ValidationError

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.classifier import ClassificationResult
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.prompt import build_instructions
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import Action, Classification, DocumentType, MessageKind
from hari_lari_expense_tracking.store import JsonlExpenseStore, JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import TODAY, make_expense, make_result, make_update

# Seller, Total Pesanan in rupiah: what is actually paid, not the lines.
PACKAGING = ("Pusat Packaging Surabaya", 436_297)
SIGNS = ("Sedhana Life", 89_432)
CREPE = ("ROSCE Official Store", 109_916)
FIRST_AID = ("ZAFRANJAYA99", 301_584)
NOTEBOOK = ("koob. Official Shop", 52_708)
SHAMPOO = ("Citra Ayu Bali", 95_138)
TRANSFER_IDR = 1_085_075  # the six totals, to the rupiah

SCREENSHOTS = {133: [PACKAGING, SIGNS], 134: [CREPE], 135: [FIRST_AID], 136: [NOTEBOOK, SHAMPOO]}
SELLERS = {name for orders in SCREENSHOTS.values() for name, _ in orders}


def order(seller: str, total: int):
    return make_expense(
        recipient=seller,
        amount=float(total),
        description=f"order from {seller}",
        category_1=Category1.OPERATIONS,
        category_2=Category2.SUPPLIES,
        transfer_txn_id=None,
    )


def screenshot(orders, **overrides) -> ClassificationResult:
    first, *rest = (order(*o) for o in orders)
    base = make_result(
        expense=first,
        document_type=DocumentType.BILL,
        note="Shopee orders being packed, paid",
    )
    return ClassificationResult(
        base.classification.model_copy(update={"documents": [first, *rest]} | overrides), base.usage
    )


def the_transfer() -> ClassificationResult:
    return make_result(
        expense=make_expense(
            recipient="BCA VA Shopee",
            amount=float(TRANSFER_IDR),
            category_1=Category1.OPERATIONS,
            category_2=Category2.SUPPLIES,
            description="reimbursement for four Shopee purchases",
            transfer_txn_id="BCA-VA-137",
        ),
        document_type=DocumentType.TRANSFER_RECEIPT,
    )


class ByMessage:
    """A classifier that answers each photo with the reading prepared for it."""

    def __init__(self, readings: dict[int, ClassificationResult]) -> None:
        self.readings = readings
        self._current = 0

    def next(self, message_id: int) -> None:
        self._current = message_id

    async def __call__(self, image, caption, neighbours="", expected=""):
        return self.readings[self._current]


@pytest.fixture
def expenses(settings) -> JsonlExpenseStore:
    return JsonlExpenseStore(settings.expenses_path)


@pytest.fixture
def readings() -> dict[int, ClassificationResult]:
    found = {number: screenshot(orders) for number, orders in SCREENSHOTS.items()}
    found[137] = the_transfer()
    return found


@pytest.fixture
def desk(telegram, settings, expenses, readings):
    classifier = ByMessage(readings)
    pipeline = ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
        classifier=classifier,
        expenses=expenses,
        recipients=RecipientBook(),
    )

    async def send(message_id: int, **kwargs):
        classifier.next(message_id)
        update = make_update(update_id=message_id, message_id=message_id, with_photo=True)
        return await pipeline.handle(Update.model_validate(update | kwargs))

    send.pipeline = pipeline
    return send


async def send_bills(desk) -> None:
    for number in SCREENSHOTS:
        assert (await desk(number)).action is Action.CREATED_EXPENSE


def assert_six_settled(rows) -> None:
    assert len(rows) == 6, [(r.vendor, r.amount_k_idr) for r in rows]
    assert {row.vendor for row in rows} == SELLERS
    assert all(row.bill_sent and row.transfer_sent for row in rows)
    assert all(row.transfer_txn_id == "BCA-VA-137" for row in rows)
    assert all(row.reimbursed_to == "BCA VA Shopee" for row in rows)
    assert all(row.transfer_photo_url.endswith("/137") for row in rows)
    by_seller = {row.vendor: row.amount_k_idr for row in rows}
    # Each bill keeps its own total, rounded up to k, not the transfer's.
    assert by_seller["ROSCE Official Store"] == 110
    assert by_seller["Pusat Packaging Surabaya"] == 437
    assert sum(by_seller.values()) == 1_088
    assert {row.bill_photo_url.rsplit("/", 1)[-1] for row in rows} == {"133", "134", "135", "136"}


def test_the_six_totals_are_the_transfer():
    assert sum(total for orders in SCREENSHOTS.values() for _, total in orders) == TRANSFER_IDR


async def test_six_orders_then_the_transfer_end_as_six_settled_rows(desk, expenses, settings):
    await send_bills(desk)

    rows = await expenses.load_expenses()
    assert len(rows) == 6
    assert not any(row.transfer_sent for row in rows)

    outcome = await desk(137)

    assert outcome.action is Action.SETTLED_MANY
    assert_six_settled(await expenses.load_expenses())
    log = JsonlMessageLog(settings.message_log_path)
    assert (await log.latest_for(settings.telegram_group_chat_id, 137)).action is (
        Action.SETTLED_MANY
    )


async def test_the_transfer_first_still_ends_as_six_settled_rows(desk, expenses, settings):
    """Sent before its bills it is filed alone, then taken over by them."""
    assert (await desk(137)).action is Action.CREATED_EXPENSE
    assert len(await expenses.load_expenses()) == 1

    # The transfer's own row stays until the last bill makes up its total.
    for number, expected in {133: 3, 134: 4, 135: 5}.items():
        await desk(number)
        assert len(await expenses.load_expenses()) == expected
    await desk(136)

    assert_six_settled(await expenses.load_expenses())
    log = JsonlMessageLog(settings.message_log_path)
    kept = await log.latest_for(settings.telegram_group_chat_id, 137)
    assert kept.action is Action.SETTLED_MANY
    assert kept.expense_id != ""


async def test_one_photo_with_two_sellers_is_two_rows_logged_once(desk, expenses, settings):
    outcome = await desk(133)

    rows = await expenses.load_expenses()
    assert outcome.action is Action.CREATED_EXPENSE
    assert [(r.vendor, r.amount_k_idr) for r in rows] == [
        ("Pusat Packaging Surabaya", 437),
        ("Sedhana Life", 90),
    ]
    assert all(r.bill_sent and not r.transfer_sent for r in rows)
    assert all(r.expense_date == TODAY for r in rows)
    lines = settings.message_log_path.read_text().splitlines()
    assert len(lines) == 1, "one classification per message"
    stored = Classification.model_validate(json.loads(lines[0])["classification"])
    assert len(stored.expenses) == 2, "the whole reading is kept, so a correction sees both"


async def test_a_doubtful_order_page_asks_about_the_whole_photo_and_files_nothing(
    desk, expenses, readings, telegram
):
    readings[133] = screenshot(SCREENSHOTS[133], amount_in_doubt=True, confidence=0.5)

    outcome = await desk(133)

    assert outcome.action is Action.ASKED_HUMAN
    assert await expenses.load_expenses() == []
    question = telegram.sent[-1][1]
    assert "2 bills on this photo" in question
    assert "Pusat Packaging Surabaya" in question and "Sedhana Life" in question


async def test_agreeing_to_a_doubtful_order_page_files_every_order(
    desk, expenses, readings, telegram
):
    readings[133] = screenshot(SCREENSHOTS[133], amount_in_doubt=True, confidence=0.5)
    await desk(133)
    question_id = telegram.last_question_id

    answer = make_update(update_id=900, message_id=900, text="ok", reply_to=question_id)
    await desk.pipeline.handle(Update.model_validate(answer))

    assert len(await expenses.load_expenses()) == 2


def test_only_a_bill_may_list_several_expenses():
    with pytest.raises(ValidationError, match="only a bill"):
        Classification(
            kind=MessageKind.EXPENSE,
            document_type=DocumentType.TRANSFER_RECEIPT,
            confidence=0.9,
            note="x",
            expense=make_expense(),
            more_expenses=[make_expense()],
        )


def test_an_ordinary_photo_reads_as_a_single_expense():
    verdict = make_result().classification
    assert verdict.more_expenses == []
    assert verdict.expenses == [verdict.expense]


def test_the_prompt_says_a_packed_marketplace_order_is_a_bill():
    text = build_instructions(TODAY)
    assert "Sedang Dikemas" in text and "Total Pesanan" in text
    assert "`documents`" in text


def test_the_prompt_says_a_reimbursement_recap_is_several_bills():
    text = build_instructions(TODAY)
    assert "reimbursement recap" in text.lower()
    assert "each data row is a separate bill" in text
    assert "total, sum or average bar" in text
