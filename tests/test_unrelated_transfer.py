"""A coincidentally sized transfer must not settle two unrelated bills.

The real sequence from the staging group: a 474 k "Fresh milk" transfer to a
dairy wholesaler on 31 October, then an Oatside oat milk bill (180 k, its
caption saying the transfer was on 2 November) and a building materials bill
(297 k). 180 + 297 = 477 k looked enough like 474 k to take the transfer over,
which wrote the wholesaler's name on both bills and orphaned the real 297 k
transfer that arrived twelve seconds after the second bill.
"""

import pytest

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.classifier import ClassificationResult
from hari_lari_expense_tracking.matching import find_early_transfer
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import DocumentType
from hari_lari_expense_tracking.store import JsonlExpenseStore, JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import days_ago, make_expense, make_result, make_update
from .test_matching import record

MILK_TRANSFER, OATSIDE_BILL, MATERIALS_BILL, MATERIALS_TRANSFER = 121, 147, 154, 155
SUPPLIES = {"category_1": Category1.OPERATIONS, "category_2": Category2.SUPPLIES}


def readings() -> dict[int, ClassificationResult]:
    return {
        MILK_TRANSFER: make_result(
            document_type=DocumentType.TRANSFER_RECEIPT,
            expense=make_expense(
                amount=474_000,
                recipient="WAHANA BOGA NUSANTARA PT",
                description="Fresh milk",
                document_date=days_ago(2),
                transfer_txn_id="TRX-MILK",
                **SUPPLIES,
            ),
        ),
        OATSIDE_BILL: make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(
                amount=179_400,
                recipient="Alfamart",
                description="Oatside oat milk",
                document_date=days_ago(0),
                transfer_txn_id=None,
                **SUPPLIES,
            ),
        ),
        MATERIALS_BILL: make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(
                amount=297_000,
                recipient="UD. REMAJA INDAH",
                description="building materials",
                transfer_txn_id=None,
            ),
        ),
        MATERIALS_TRANSFER: make_result(
            document_type=DocumentType.TRANSFER_RECEIPT,
            expense=make_expense(
                amount=297_000,
                recipient="I WAYAN GEDE IMAGINARY",
                description="Building materials",
                transfer_txn_id="TRX-MATERIALS",
            ),
        ),
    }


@pytest.fixture
def expenses(settings) -> JsonlExpenseStore:
    return JsonlExpenseStore(settings.expenses_path)


@pytest.fixture
def desk(telegram, settings, expenses):
    found = readings()
    current = {"id": 0}

    async def classify(image, caption, neighbours="", expected=""):
        return found[current["id"]]

    pipeline = ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
        classifier=classify,
        expenses=expenses,
        recipients=RecipientBook(),
    )

    async def send(message_id: int, **kwargs):
        current["id"] = message_id
        update = make_update(update_id=message_id, message_id=message_id, with_photo=True)
        return await pipeline.handle(Update.model_validate(update | kwargs))

    return send


def caption(message_id: int, text: str, days: int = 0) -> dict:
    update = make_update(
        update_id=message_id,
        message_id=message_id,
        with_photo=True,
        caption=text,
        sent_days_ago=days,
    )
    return update


async def the_real_sequence(desk):
    await desk(MILK_TRANSFER)
    await desk(OATSIDE_BILL)
    await desk(MATERIALS_BILL)
    await desk(MATERIALS_TRANSFER)


async def test_the_milk_transfer_does_not_settle_the_two_bills(desk, expenses):
    await the_real_sequence(desk)

    rows = {row.amount_k_idr: row for row in await expenses.load_expenses()}
    assert set(rows) == {474, 180, 297}, "the milk transfer row is still there"
    milk = rows[474]
    assert milk.transfer_sent and not milk.bill_sent
    assert milk.vendor == "WAHANA BOGA NUSANTARA PT"
    oatside = rows[180]
    assert oatside.bill_sent and not oatside.transfer_sent
    assert oatside.reimbursed_to == ""
    assert "settled together" not in oatside.comment


async def test_the_exact_297k_transfer_settles_the_297k_bill(desk, expenses):
    await the_real_sequence(desk)

    rows = {row.amount_k_idr: row for row in await expenses.load_expenses()}
    materials = rows[297]
    assert materials.bill_sent and materials.transfer_sent
    assert materials.reimbursed_to == "I WAYAN GEDE IMAGINARY"
    assert materials.transfer_txn_id == "TRX-MATERIALS"
    assert materials.transfer_photo_url.endswith(f"/{MATERIALS_TRANSFER}")


# --- the same numbers, one rule at a time -------------------------------- #

MILK = record(
    "exp_a_milk",
    amount_k_idr=474,
    vendor="WAHANA BOGA NUSANTARA PT",
    transfer_sent=True,
    transfer_txn_id="TRX-MILK",
).model_copy(
    update={"description": "Fresh milk", **SUPPLIES},
)


def bill_row(expense_id: str, amount_k: int, **update):
    return record(expense_id, amount_k_idr=amount_k, bill_sent=True).model_copy(update=update)


def test_a_wholesaler_transfer_is_not_linked_to_a_building_materials_bill():
    oatside = bill_row("exp_b", 180, description="Oatside oat milk", vendor="Alfamart", **SUPPLIES)
    materials = bill_row("exp_c", 297, vendor="UD. REMAJA INDAH")

    assert find_early_transfer([materials], [MILK, oatside, materials], RecipientBook()) is None, (
        "477 k against 474 k is a coincidence without a link"
    )


def test_two_bills_that_are_linked_but_three_k_off_still_do_not_settle():
    first = bill_row("exp_b", 180, description="oat milk", **SUPPLIES)
    second = bill_row("exp_c", 297, description="milk powder", **SUPPLIES)

    assert find_early_transfer([second], [MILK, first, second], RecipientBook()) is None


def test_two_linked_bills_that_add_up_exactly_still_settle():
    first = bill_row("exp_b", 180, description="oat milk", **SUPPLIES)
    second = bill_row("exp_c", 294, description="milk powder", **SUPPLIES)

    early = find_early_transfer([second], [MILK, first, second], RecipientBook())

    assert early is not None
    assert {bill.expense_id for bill in early.bills} == {"exp_b", "exp_c"}


def test_a_bill_with_an_exact_transfer_of_its_own_is_not_drawn_into_a_combination():
    first = bill_row("exp_b", 180, description="oat milk", **SUPPLIES)
    second = bill_row("exp_c", 294, description="milk powder", **SUPPLIES)
    its_own = record("exp_d", amount_k_idr=294, transfer_sent=True, transfer_txn_id="TRX-294")

    assert find_early_transfer([second], [MILK, first, second, its_own], RecipientBook()) is None


def test_a_transfer_dated_away_from_a_stated_transfer_date_is_not_a_candidate():
    from datetime import date

    milk = MILK.model_copy(update={"expense_date": date(2026, 10, 31)})
    first = bill_row(
        "exp_b",
        180,
        description="oat milk",
        expense_date=date(2026, 11, 2),
        comment="date given by hand",
        **SUPPLIES,
    )
    second = bill_row(
        "exp_c",
        294,
        description="milk powder",
        expense_date=date(2026, 11, 2),
        **SUPPLIES,
    )

    assert find_early_transfer([second], [milk, first, second], RecipientBook()) is None


def test_the_newest_unpaid_bills_are_considered_first():
    from hari_lari_expense_tracking.matching import MAX_UNPAID_CONSIDERED, _unpaid

    rows = [
        bill_row(f"exp_{n}", 10, bill_photo_url=f"https://t.me/c/1/{n}")
        for n in range(1, MAX_UNPAID_CONSIDERED + 3)
    ]

    kept = {row.expense_id for row in _unpaid(rows)}

    assert "exp_1" not in kept and "exp_2" not in kept, "the oldest messages drop out"
    assert f"exp_{MAX_UNPAID_CONSIDERED + 2}" in kept
