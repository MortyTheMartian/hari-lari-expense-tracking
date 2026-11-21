"""One transfer paying off several bills at once.

Five bills photographed one by one become five rows, and the transfer settling
them matches none of them on its own. Filing a sixth row for the full total is
the one mistake that overstates a month, so this is the dangerous case.
"""

from datetime import date

import pytest

from hari_lari_expense_tracking.matching import MatchKind, find_match
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import Category1, Category2, DocumentType

from .conftest import make_expense
from .test_matching import record


@pytest.fixture
def recipients() -> RecipientBook:
    return RecipientBook()


def bills(*amounts_k: int):
    """Unpaid bills, each from a different shop, all within a few days."""
    return [
        record(
            f"exp_2026110{n}_bill{n}",
            amount_k_idr=amount,
            vendor=f"Shop {n}",
            expense_date=date(2026, 11, 2),
            bill_sent=True,
        )
        for n, amount in enumerate(amounts_k, start=1)
    ]


def transfer_of(amount_k: int, **overrides):
    fields = {
        "amount": amount_k * 1000.0,
        "recipient": "NI WAYAN EXAMPLE",
        "document_date": "2026-11-04",
        "transfer_txn_id": "TRX-BATCH",
    }
    return make_expense(**(fields | overrides))


def match(incoming, existing, recipients):
    return find_match(incoming, DocumentType.TRANSFER_RECEIPT, existing, recipients)


def test_the_real_batch_of_five_settles_despite_the_rounding(recipients):
    """The amounts actually photographed on 4 November 2026.

    Rounding each bill up to the next thousand puts the five rows 2 k IDR above
    the one transfer, because the transfer is rounded up once and the bills five
    times. Every figure here is correct, so this has to settle rather than ask.
    """
    existing = bills(136, 99, 107, 380, 260)  # 982 k once rounded

    result = match(transfer_of(980), existing, recipients)  # 979,712 IDR

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 5


def test_a_sixth_bill_does_not_fall_outside_the_rounding(recipients):
    """Slack has to grow with the batch, or large batches become unmatchable."""
    existing = bills(136, 99, 107, 380, 260, 150)  # each rounded up by nearly 1 k

    result = match(transfer_of(1_126), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 6


def test_a_transfer_for_the_total_settles_every_bill_in_the_batch(recipients):
    existing = bills(269, 150, 80, 1_200, 45)

    result = match(transfer_of(1_744), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 5
    assert {c.expense_id for c in result.candidates} == {c.expense_id for c in existing}


def test_only_the_bills_that_add_up_are_settled(recipients):
    """The rest are still owed, so they must be left alone."""
    existing = bills(269, 150, 80, 1_200, 45)

    result = match(transfer_of(419), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert sorted(c.amount_k_idr for c in result.candidates) == [150, 269]


def test_a_single_bill_is_still_the_ordinary_one_to_one_match(recipients):
    """The batch rule must not take over the common case."""
    existing = bills(269, 1_200)

    result = match(transfer_of(269), existing, recipients)

    assert result.kind is MatchKind.ENRICH
    assert result.expense is not None
    assert result.expense.amount_k_idr == 269


def test_one_bill_of_the_exact_amount_is_preferred_over_a_combination(recipients):
    """300 could be the 300 bill, or 100 + 200. The single bill wins.

    Guessing wrong here is recoverable and visible: the bills that were really
    paid stay marked unpaid in the sheet, which is a gap you can see, not a
    double count. So this takes the simpler reading instead of asking.
    """
    existing = bills(100, 200, 300)

    result = match(transfer_of(300), existing, recipients)

    assert result.kind is MatchKind.ENRICH
    assert result.expense is not None
    assert result.expense.amount_k_idr == 300


def test_two_combinations_that_both_add_up_are_a_question(recipients):
    existing = bills(100, 300, 150, 250)

    result = match(transfer_of(400), existing, recipients)

    assert result.kind is MatchKind.ASK, "100+300 and 150+250 both make 400"
    assert "different sets" in result.reason
    assert len(result.candidates) == 4, "all four are worth showing"


def test_bills_already_paid_are_not_settled_twice(recipients):
    existing = [
        record("exp_a", amount_k_idr=269, bill_sent=True, transfer_sent=True),
        record("exp_b", amount_k_idr=150, bill_sent=True, transfer_sent=True),
    ]

    result = match(transfer_of(419), existing, recipients)

    assert result.kind is MatchKind.NEW


def test_a_transfer_far_larger_than_the_unpaid_bills_is_simply_new(recipients):
    """A supplier paid directly has nothing to do with two small open bills."""
    existing = bills(269, 150)  # 419 k, well under half of the transfer

    result = match(transfer_of(2_000), existing, recipients)

    assert result.kind is MatchKind.NEW


def test_a_transfer_that_overshoots_the_unpaid_bills_asks(recipients):
    """The real shape of a batch with one bill unreadable.

    Four legible bills came to 722 k and the transfer to 980 k. Filing the
    transfer as its own expense counts the whole reimbursement twice, which is
    worse than a question, so the gap is put to a person instead.
    """
    existing = bills(136, 99, 107, 380)

    result = match(transfer_of(980), existing, recipients)

    assert result.kind is MatchKind.ASK
    assert "258 k IDR is unaccounted for" in result.reason
    assert len(result.candidates) == 4, "every unpaid bill, so the batch is visible"


def test_the_question_says_a_bill_is_probably_missing(recipients):
    existing = bills(136, 99, 107, 380)

    result = match(transfer_of(980), existing, recipients)

    assert "missing or unreadable" in result.reason


def test_a_small_fee_on_the_transfer_does_not_prevent_the_match(recipients):
    """Bank fees and rounding move the total by a rupiah or two."""
    existing = bills(269, 150)

    result = match(transfer_of(420), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 2


# --- a bulk reimbursement is matched with some lenience ------------------ #

SIX_ORDERS_K = (437, 90, 110, 302, 53, 96)  # each rounded up: 1,088 k


def test_six_rounded_up_orders_settle_against_the_exact_transfer(recipients):
    """1,085,075 IDR is 1,086 k, while the six bills round up to 1,088 k."""
    result = match(transfer_of(1_086), bills(*SIX_ORDERS_K), recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 6


@pytest.mark.parametrize("transfer_k", [1_080, 1_083, 1_091, 1_094])
def test_a_fee_or_voucher_drift_of_a_few_k_still_settles(recipients, transfer_k):
    result = match(transfer_of(transfer_k), bills(*SIX_ORDERS_K), recipients)

    assert result.kind is MatchKind.SETTLE_MANY


def test_a_transfer_well_away_from_the_total_does_not_settle(recipients):
    result = match(transfer_of(1_110), bills(*SIX_ORDERS_K), recipients)

    assert result.kind is not MatchKind.SETTLE_MANY


def test_bills_dated_days_from_the_transfer_still_settle(recipients):
    """A marketplace page is dated by its ship-by day or the day it was sent."""
    existing = [
        bill.model_copy(update={"expense_date": date(2026, 11, day)})
        for bill, day in zip(bills(*SIX_ORDERS_K), (3, 3, 4, 6, 9, 11), strict=True)
    ]

    result = match(transfer_of(1_086, document_date="2026-11-01"), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 6


def test_bills_a_month_from_the_transfer_do_not_settle(recipients):
    existing = [
        bill.model_copy(update={"expense_date": date(2026, 10, 1)}) for bill in bills(*SIX_ORDERS_K)
    ]

    result = match(transfer_of(1_086, document_date="2026-11-01"), existing, recipients)

    assert result.kind is not MatchKind.SETTLE_MANY


def test_a_subset_on_the_edge_of_the_slack_does_not_beat_the_exact_whole(recipients):
    """The reimbursement recap of 12 November 2026.

    Four of the six bills came to 532 k, 9 k short of the 541 k transfer, which
    is exactly the slack a four-bill set is allowed, so the search stopped there
    and left the 3 k and 6 k bills unpaid. All six add up exactly.
    """
    existing = bills(81, 3, 6, 39, 187, 225)

    result = match(transfer_of(541), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 6


def test_a_larger_set_that_fits_no_better_does_not_replace_a_smaller_one(recipients):
    """A bill worth nothing must not turn an exact pair into a question."""
    existing = bills(300, 200, 0)

    result = match(transfer_of(500), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 2


def test_a_batch_of_ten_bills_settles(recipients):
    """The cap is ten, and the search must still finish and find the one set."""
    existing = bills(81, 3, 6, 39, 187, 225, 54, 112, 18, 275)  # 1,000 k

    result = match(transfer_of(1_000), existing, recipients)

    assert result.kind is MatchKind.SETTLE_MANY
    assert len(result.candidates) == 10


# Six marketplace orders photographed on 11 November 2026, messages 138 to 141,
# and the one Shopee payment for them at 143. Nothing but the run links them:
# every order is a different shop and kind, and the payment says only "Shopee".
SHOPEE_ORDERS = [
    (138, 437, Category1.OPERATIONS, Category2.SUPPLIES, "paper food bags"),
    (138, 90, Category1.CONSTRUCTION, Category2.SPACE_FIT_OUT, "acrylic door signs"),
    (139, 110, Category1.OPERATIONS, Category2.TOOLS_EQUIPMENT, "crepe maker"),
    (140, 302, Category1.OPERATIONS, Category2.SUPPLIES, "first-aid supplies"),
    (141, 53, Category1.OPERATIONS, Category2.OFFICE_ADMIN, "notebook"),
    (141, 96, Category1.OPERATIONS, Category2.STAFF_EXPENSES, "coconut shampoo"),
]


def sent_bills(orders=SHOPEE_ORDERS):
    return [
        record(
            f"exp_20261111_order{n}",
            amount_k_idr=amount,
            vendor=f"Shop {n}",
            expense_date=date(2026, 11, 11),
            bill_sent=True,
        ).model_copy(
            update={
                "category_1": category_1,
                "category_2": category_2,
                "description": what,
                "bill_photo_url": f"https://t.me/c/7654321098/{message}",
            }
        )
        for n, (message, amount, category_1, category_2, what) in enumerate(orders, start=1)
    ]


def shopee_payment(amount_k: int = 1_086):
    return transfer_of(
        amount_k,
        category_1=Category1.OTHER,
        category_2=Category2.UNCATEGORISED,
        description="Shopee payment",
        recipient="Moritz Vetter",
        document_date="2026-11-01",
    )


def sent_after(incoming, existing, recipients, message_number: int):
    return find_match(
        incoming,
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
        received_on=date(2026, 11, 11),
        message_number=message_number,
    )


def test_the_run_of_bills_sent_just_before_a_transfer_settles_with_nothing_else_in_common(
    recipients,
):
    existing = sent_bills()

    result = sent_after(shopee_payment(), existing, recipients, message_number=143)

    assert result.kind is MatchKind.SETTLE_MANY
    assert {c.expense_id for c in result.candidates} == {c.expense_id for c in existing}


def test_the_same_bills_further_back_are_a_question(recipients):
    """Out of adjacent reach of the newest order, the run is just amounts adding up."""
    result = sent_after(shopee_payment(), sent_bills(), recipients, message_number=150)

    assert result.kind is MatchKind.ASK
    assert result.settles_together


def test_a_run_that_skips_an_unpaid_bill_is_not_the_batch_that_was_sent(recipients):
    """138 to 141 add up only if the 999 k bill at 140 is left out, so they were not sent as one."""
    orders = [*SHOPEE_ORDERS[:3], (140, 999, Category1.OTHER, Category2.UNCATEGORISED, "x")]
    existing = sent_bills([*orders, *SHOPEE_ORDERS[3:]])

    result = sent_after(shopee_payment(), existing, recipients, message_number=143)

    assert result.kind is MatchKind.ASK


def test_older_unpaid_bills_that_happen_to_add_up_are_not_settled_on_one_link(recipients):
    """A 465 k transfer for beer once settled a crepe maker, first aid and a notebook.

    They were among the unpaid bills a few days earlier, and their sum fit; the
    one shared category was all that linked any of them.
    """
    existing = sent_bills()
    beer = transfer_of(
        465,
        category_1=Category1.OPERATIONS,
        category_2=Category2.SUPPLIES,
        description="beer",
        recipient="NI PUTU SAMPLE",
        document_date="2026-11-07",
    )

    result = sent_after(beer, existing, recipients, message_number=250)

    assert result.kind is not MatchKind.SETTLE_MANY
