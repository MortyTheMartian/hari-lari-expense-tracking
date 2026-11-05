"""Checking the books rather than the decision that wrote them.

Calibration is the whole value here. The two double counts of 5 November 2026
have to be found, and the 434 rows kept by hand before any of this existed have
to stay silent, because a check that cries wolf every week is a check nobody
reads. Both of those are asserted below with the real shapes of the data.
"""

from datetime import date

import pytest

from hari_lari_expense_tracking.audit import Suspicion, audit, summarise
from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.schema import SHARE_OF_A_PAYMENT, ExpenseRecord

TODAY = date(2026, 11, 5)


def row(
    expense_id="exp_20261105_aaaaaa",
    amount_k_idr=534,
    when=date(2026, 11, 5),
    vendor="TOKO 39",
    reimbursed_to="",
    bill=False,
    transfer=False,
    photos=True,
    comment="",
    transfer_txn_id="",
) -> ExpenseRecord:
    return ExpenseRecord(
        expense_id=expense_id,
        expense_date=when,
        category_1=Category1.OPERATIONS,
        category_2=Category2.SUPPLIES,
        description="kitchen ingredients",
        vendor=vendor,
        reimbursed_to=reimbursed_to,
        bill_sent=bill,
        transfer_sent=transfer,
        amount_k_idr=amount_k_idr,
        comment=comment,
        transfer_txn_id=transfer_txn_id,
        bill_photo_url="https://t.me/c/1/1" if photos and bill else None,
        transfer_photo_url="https://t.me/c/1/2" if photos and transfer else None,
    )


def a_share(expense_id: str, txn: str = "TVA2268776500") -> ExpenseRecord:
    """Half of a 7,000 k wage transfer, as the splitting writes it."""
    return row(
        expense_id=expense_id,
        amount_k_idr=3_500,
        vendor="DNID YUDXXXXX",
        transfer=True,
        comment=f"{SHARE_OF_A_PAYMENT}, split by @owner: half each",
        transfer_txn_id=txn,
    )


def kinds(findings) -> list[Suspicion]:
    return [finding.suspicion for finding in findings]


# --- the double count, which is the point ------------------------------- #


def test_a_bill_and_a_transfer_of_the_same_amount_are_one_expense_twice():
    """533,775 on 5 November 2026: the till receipt and the transfer paying it
    back, filed as two expenses. Nothing in the books said so."""
    findings = audit(
        [
            row(expense_id="exp_bill", amount_k_idr=534, when=TODAY, bill=True),
            row(
                expense_id="exp_transfer",
                amount_k_idr=534,
                when=date(2026, 10, 28),
                vendor="RECIPIENT THREE AAAAA",
                transfer=True,
            ),
        ],
        as_of=TODAY,
    )

    assert Suspicion.COUNTED_TWICE in kinds(findings)
    doubled = next(f for f in findings if f.suspicion is Suspicion.COUNTED_TWICE)
    assert doubled.at_stake_k_idr == 534, "what comes off the total if it is right"


def test_what_is_at_stake_is_said_in_money():
    """The number that decides whether this is worth anyone's afternoon."""
    findings = audit(
        [
            row(expense_id="exp_bill", amount_k_idr=830, bill=True),
            row(
                expense_id="exp_transfer",
                amount_k_idr=830,
                when=date(2026, 10, 29),
                vendor="KETUT SAMPLER",
                transfer=True,
            ),
        ],
        as_of=TODAY,
    )

    assert "830 k IDR of that may be counted twice" in summarise(findings, [])


def test_a_bill_already_settled_is_not_a_double_count():
    """One row holding both halves is the normal, correct shape."""
    findings = audit([row(bill=True, transfer=True, reimbursed_to="PUTRA NOMINAL")], as_of=TODAY)

    assert Suspicion.COUNTED_TWICE not in kinds(findings)


def test_halves_months_apart_are_two_expenses():
    findings = audit(
        [
            row(expense_id="exp_bill", amount_k_idr=640, when=date(2026, 6, 1), bill=True),
            row(expense_id="exp_transfer", amount_k_idr=640, when=TODAY, transfer=True),
        ],
        as_of=TODAY,
    )

    assert Suspicion.COUNTED_TWICE not in kinds(findings)


# --- calibration against how a cafe actually buys ----------------------- #


@pytest.mark.parametrize(
    ("what", "amount", "vendor", "dates"),
    [
        (
            "coffee beans most weeks",
            640,
            "I Made Fictional",
            [(9, 19), (10, 4), (10, 13), (10, 18)],
        ),
        ("milk every fortnight", 474, "Wahana Boga Nusantara PT", [(9, 11), (9, 25), (10, 13)]),
        ("a weekly salary", 3980, "Recipient One Example Aa", [(6, 20), (6, 27)]),
        ("printing twice a week apart", 69, "Recipient Three Aaaaa", [(10, 8), (10, 15)]),
    ],
)
def test_reordering_the_same_thing_at_the_same_price_is_not_a_finding(what, amount, vendor, dates):
    """All four are real, from the rows kept by hand. A repeated amount on its
    own raised 27 of these and not one real duplicate."""
    findings = audit(
        [
            row(
                expense_id=f"exp_{month}_{day}",
                amount_k_idr=amount,
                when=date(2026, month, day),
                vendor=vendor,
                bill=True,
                transfer=True,
            )
            for month, day in dates
        ],
        as_of=TODAY,
    )

    assert findings == [], what


def test_the_same_amount_to_the_same_party_on_one_day_is_worth_a_look():
    """Which is the narrow shape that is actually odd."""
    findings = audit(
        [
            row(expense_id="exp_one", bill=True, transfer=True),
            row(expense_id="exp_two", bill=True, transfer=True),
        ],
        as_of=TODAY,
    )

    assert kinds(findings) == [Suspicion.REPEATED_AMOUNT]
    assert "one purchase filed 2 times" in findings[0].why


def test_two_halves_of_a_divided_payment_are_not_the_same_purchase_twice():
    """An even split is the ordinary case and must not raise anything.

    Half the wages to the cook and half to the builder gives two rows with
    the same amount, payee and day, which is the shape of a double filing.
    Left unexcused, every 50/50 split would cry wolf -- and a check nobody
    reads finds nothing.
    """
    findings = audit([a_share("exp_one"), a_share("exp_two")], as_of=TODAY)

    assert findings == []


def test_a_receipt_filed_twice_is_still_caught_when_it_says_it_is_a_share():
    """The excuse needs both halves, so a copied comment is not enough.

    A duplicate carries the same transaction id as a share does, and could
    carry the same comment if a row were copied, so neither on its own may
    buy silence.
    """
    findings = audit(
        [a_share("exp_one"), a_share("exp_two", txn="A-DIFFERENT-PAYMENT")], as_of=TODAY
    )

    assert kinds(findings) == [Suspicion.REPEATED_AMOUNT]


# --- the history is history --------------------------------------------- #


def test_hand_kept_rows_are_not_held_to_what_the_bot_promises():
    """They have no Expense ID, no photo links and often one side of the
    paperwork. They are not mistakes, and judging them would bury the rest."""
    findings = audit(
        [
            ExpenseRecord(
                expense_id="row 214",
                expense_date=date(2026, 6, 1),
                category_1=Category1.OPERATIONS,
                category_2=Category2.SUPPLIES,
                description="rice and oil",
                vendor="PASAR UBUD",
                bill_sent=True,
                amount_k_idr=120,
            )
        ],
        as_of=TODAY,
    )

    assert findings == []


def test_a_row_of_ours_with_no_photo_cannot_be_checked():
    findings = audit([row(bill=True, photos=False)], as_of=TODAY)

    assert Suspicion.NO_EVIDENCE in kinds(findings)


def test_our_bill_left_unpaid_for_a_month_is_reported():
    findings = audit(
        [row(expense_id="exp_old", when=date(2026, 9, 1), bill=True)],
        as_of=TODAY,
    )

    assert Suspicion.UNPAID in kinds(findings)


def test_clean_books_say_so_plainly():
    rows = [row(bill=True, transfer=True, reimbursed_to="PUTRA NOMINAL")]

    assert summarise(audit(rows, as_of=TODAY), rows) == "1 rows, 534 k IDR. Nothing looks wrong."
