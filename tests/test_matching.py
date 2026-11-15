"""Whether a document belongs to an expense we already hold.

The cases here are drawn from the existing spreadsheet: a transfer sent twice
with one transaction id, bank names truncated at 24 characters, and bills paid
days after they were issued.
"""

from datetime import date

import pytest

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.matching import (
    MatchKind,
    find_match,
    normalise_txn,
)
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import (
    Currency,
    DocumentType,
    ExpenseRecord,
)

from .conftest import TODAY, make_expense


@pytest.fixture
def recipients() -> RecipientBook:
    return RecipientBook({"Recipient One Example Ab": "Recipient One Example Aa"})


def record(
    expense_id: str = f"exp_{TODAY:%Y%m%d}_aaa111",
    *,
    amount_k_idr: int = 103,
    vendor: str = "I Wayan Test",
    reimbursed_to: str = "",
    # The fixtures' own day, since an incoming document from `make_expense`
    # carries that date and these two are compared constantly. The explicit
    # dates below are the real intervals from the spreadsheet and stay as
    # written; it is only the pairing of the two defaults that has to hold.
    expense_date: date | None = TODAY,
    bill_sent: bool = False,
    transfer_sent: bool = False,
    transfer_txn_id: str | None = None,
) -> ExpenseRecord:
    return ExpenseRecord(
        expense_id=expense_id,
        expense_date=expense_date,
        category_1=Category1.CONSTRUCTION,
        category_2=Category2.CONSTRUCTION_MATERIALS,
        description="cement and sand",
        vendor=vendor,
        reimbursed_to=reimbursed_to,
        bill_sent=bill_sent,
        transfer_sent=transfer_sent,
        amount_k_idr=amount_k_idr,
        transfer_txn_id=transfer_txn_id,
    )


def match(incoming, document_type, existing, recipients, received_on=None):
    return find_match(incoming, document_type, existing, recipients, received_on)


# --- the transaction id is decisive ------------------------------------- #


def test_the_same_transaction_id_is_the_same_payment(recipients):
    """The case the Uncertainties sheet records: one payment, sent twice."""
    existing = [record(transfer_sent=True, transfer_txn_id="TRX-9981")]

    result = match(
        make_expense(transfer_txn_id="TRX-9981"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.DUPLICATE
    assert result.expense is existing[0]


def test_a_transaction_id_outranks_a_different_amount_and_recipient(recipients):
    """A reference identifies the payment itself, so nothing else can override it."""
    existing = [
        record(
            amount_k_idr=999,
            vendor="Someone Else Entirely",
            expense_date=date(2026, 1, 1),
            transfer_sent=True,
            transfer_txn_id="TRX-9981",
        )
    ]

    result = match(
        make_expense(transfer_txn_id="trx 9981"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.DUPLICATE


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("TRX-9981", "trx 9981"),
        ("1234/5678", "1234-5678"),
        ("ABC 123", "abc-123"),
        ("No. Ref 1234", "no ref 1234"),
    ],
)
def test_references_are_compared_without_punctuation_or_case(left, right):
    assert normalise_txn(left) == normalise_txn(right)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("TRX-9981", "TRX-9982"),
        # Label words are deliberately not stripped. This rule overrides amount,
        # date and recipient, so it stays strict: two references that differ at
        # all are treated as two payments.
        ("No. Ref 1234", "1234"),
    ],
)
def test_references_that_differ_at_all_are_kept_apart(left, right):
    assert normalise_txn(left) != normalise_txn(right)


# --- a receipt completing a bill --------------------------------------- #


def test_a_receipt_settles_the_bill_it_matches(recipients):
    existing = [record(bill_sent=True)]

    result = match(
        make_expense(transfer_txn_id="TRX-1"), DocumentType.TRANSFER_RECEIPT, existing, recipients
    )

    assert result.kind is MatchKind.ENRICH
    assert result.expense is existing[0]
    assert "had a bill but no transfer" in result.reason


def test_a_bill_documents_the_transfer_it_matches(recipients):
    existing = [record(transfer_sent=True, transfer_txn_id="TRX-1")]

    result = match(make_expense(transfer_txn_id=None), DocumentType.BILL, existing, recipients)

    assert result.kind is MatchKind.ENRICH
    assert "had a transfer but no bill" in result.reason


def test_a_bill_paid_a_few_days_later_still_matches(recipients):
    existing = [record(expense_date=date(2026, 11, 1), bill_sent=True)]

    result = match(
        make_expense(document_date="2026-11-06", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


def test_a_payment_long_after_the_bill_is_treated_as_separate(recipients):
    existing = [record(expense_date=date(2026, 9, 1), bill_sent=True)]

    result = match(
        make_expense(document_date="2026-11-04", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


# --- truncated and aliased names --------------------------------------- #


def test_a_name_truncated_by_the_bank_app_matches_the_full_one(recipients):
    existing = [record(vendor="Recipient Two Example Aaa Bbbb", bill_sent=True)]

    result = match(
        make_expense(recipient="Recipient Two Example Aaa", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


def test_a_known_misspelling_matches_through_the_alias_file(recipients):
    existing = [record(vendor="Recipient One Example Aa", bill_sent=True)]

    result = match(
        make_expense(recipient="Recipient One Example Ab", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("I Wayan Test", "I Kadek Invented"),
        # "Ni Wayan" begins many Balinese names, so a short shared prefix is
        # not evidence; MIN_PREFIX exists for exactly this.
        ("Ni Wayan", "Ni Wayan Example"),
        # The old sheet has 13 rows whose recipient is just "?".
        ("?", "?"),
    ],
)
def test_names_that_do_not_confirm_each_other_are_not_treated_as_one_party(recipients, left, right):
    """What a name settles, now that it no longer gates matching.

    Agreement decides how far apart the dates may be and whether a payee is
    recorded as a reimbursement, so these cases must still be told apart even
    though amount and date can pair the documents anyway.
    """
    assert not recipients.same(left, right)


def test_a_transfer_to_a_different_party_settles_the_bill_it_matches(recipients):
    """The reimbursement case, which is the normal one here.

    A bill from a shop and the transfer paying back the staff member who bought
    the goods name different parties by design, so insisting the names agree
    produced two rows for one expense: a fruit bill from TRIGUNA BUAH and a
    269,000 transfer to NI WAYAN EXAMPLE.
    """
    existing = [record(vendor="TRIGUNA BUAH", amount_k_idr=269, bill_sent=True)]

    result = match(
        make_expense(recipient="NI WAYAN EXAMPLE", amount=269_000.0, transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH
    assert "reimbursement" in result.reason


def test_a_transfer_a_week_after_a_bill_of_the_same_size_is_a_question(recipients):
    """What happened to 533,775 on 5 November 2026.

    A till receipt with no legible date, filed under the day it was
    photographed, and the transfer reimbursing it dated eight days earlier.
    Read as unrelated, both halves went into the books, counting the expense
    twice. The amounts agree to the rupiah, so this is a question.
    """
    existing = [
        record(
            vendor="TRIGUNA BUAH",
            amount_k_idr=269,
            expense_date=date(2026, 11, 4),
            bill_sent=True,
        )
    ]

    result = match(
        make_expense(
            recipient="NI WAYAN EXAMPLE",
            document_date="2026-11-12",
            amount=269_000.0,
            transfer_txn_id="TRX-1",
        ),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ASK
    assert result.expense is not None, "and it names the one to merge with on a yes"
    assert "4 November" in result.reason and "12 November" in result.reason, "both dates"


def test_a_transfer_months_after_a_bill_of_the_same_size_is_separate(recipients):
    """Past a month the same round figure is two purchases, not one expense."""
    existing = [
        record(
            vendor="TRIGUNA BUAH",
            amount_k_idr=269,
            expense_date=date(2026, 8, 4),
            bill_sent=True,
        )
    ]

    result = match(
        make_expense(
            recipient="NI WAYAN EXAMPLE",
            document_date="2026-11-12",
            amount=269_000.0,
            transfer_txn_id="TRX-1",
        ),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


def test_a_bill_arriving_weeks_after_its_transfer_is_a_question(recipients):
    """What happened to 830,000: a gardener's nota giving only "Oktober 2026",
    paid on the 29th, and the two filed as separate expenses."""
    existing = [
        record(
            vendor="KETUT SAMPLER",
            amount_k_idr=830,
            expense_date=date(2026, 10, 29),
            transfer_sent=True,
        )
    ]

    result = match(
        make_expense(
            recipient="Kebun Lari Lari",
            document_date=None,
            amount=830_000.0,
            transfer_txn_id=None,
        ),
        DocumentType.BILL,
        existing,
        recipients,
        received_on=date(2026, 11, 5),
    )

    assert result.kind is MatchKind.ASK
    assert result.expense is not None
    assert "29 October" in result.reason and "5 November" in result.reason


# --- the cases that need a person -------------------------------------- #


def test_two_identical_unpaid_bills_mean_the_receipt_is_ambiguous(recipients):
    existing = [
        record("exp_a", bill_sent=True),
        record("exp_b", bill_sent=True),
    ]

    result = match(
        make_expense(transfer_txn_id="TRX-1"), DocumentType.TRANSFER_RECEIPT, existing, recipients
    )

    assert result.kind is MatchKind.ASK
    assert len(result.candidates) == 2


def test_a_second_receipt_for_a_settled_expense_is_a_question(recipients):
    """An instalment and a payment documented twice look identical from here."""
    existing = [record(bill_sent=True, transfer_sent=True, transfer_txn_id="TRX-EARLIER")]

    result = match(
        make_expense(transfer_txn_id="TRX-LATER"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ASK
    assert "second instalment" in result.reason


def test_the_same_bill_again_is_a_question_not_a_silent_duplicate(recipients):
    """Bills have no reference, so two identical purchases cannot be ruled out."""
    existing = [record(bill_sent=True)]

    result = match(make_expense(transfer_txn_id=None), DocumentType.BILL, existing, recipients)

    assert result.kind is MatchKind.ASK
    assert "second identical purchase" in result.reason


def test_an_amount_close_but_not_equal_is_a_question(recipients):
    existing = [record(amount_k_idr=104, bill_sent=True)]

    result = match(
        make_expense(amount=102_500.0, transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ASK
    assert "not equal" in result.reason


def test_a_clearly_different_amount_is_simply_a_new_expense(recipients):
    existing = [record(amount_k_idr=4_512, bill_sent=True)]

    result = match(
        make_expense(amount=102_500.0, transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


def test_a_foreign_currency_document_is_always_a_question(recipients):
    """The sheet totals in IDR only, so no rate may be invented to compare."""
    result = match(
        make_expense(
            currency=Currency.EUR,
            amount=37.38,
            category_1=Category1.MARKETING,
            category_2=Category2.IT_SERVICES,
            recipient="GoDaddy",
        ),
        DocumentType.BILL,
        [],
        recipients,
    )

    assert result.kind is MatchKind.ASK
    assert "EUR" in result.reason


def test_the_first_expense_of_all_is_new(recipients):
    result = match(make_expense(), DocumentType.TRANSFER_RECEIPT, [], recipients)

    assert result.kind is MatchKind.NEW


# --- an answer to "which of these?" picks the row it names --------------- #


def test_an_answer_naming_one_payee_chooses_that_candidate(recipients):
    """Two unpaid transfers of 123 k: "matches I Wayan Test" must not file a third row."""
    from hari_lari_expense_tracking.matching import resolve_by_answer

    test = record(
        "exp_20261106_c5e63c", amount_k_idr=123, vendor="I WAYAN TEST", transfer_sent=True
    )
    laundry = record(
        "exp_20261103_2b94a8", amount_k_idr=123, vendor="DNID YUDXXXXX", transfer_sent=True
    )
    asked = match(
        make_expense(recipient="UD. CIPTA KARYA", amount=123_000.0),
        DocumentType.BILL,
        [test, laundry],
        recipients,
    )
    assert asked.kind is MatchKind.ASK and asked.expense is None

    chosen = resolve_by_answer(
        asked, "@Someone: 123k matches I Wayan Test transfer", recipients, "UD. CIPTA KARYA"
    )
    assert chosen.kind is MatchKind.ENRICH
    assert chosen.expense is test

    vague = resolve_by_answer(asked, "@Someone: Yes", recipients, "UD. CIPTA KARYA")
    assert vague is asked
