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
    DocStatus,
    DocumentType,
    ExpenseRecord,
    PaymentMethod,
    ReviewStatus,
)

from .conftest import make_expense


@pytest.fixture
def recipients() -> RecipientBook:
    return RecipientBook({"Recipient One Example Ab": "Recipient One Example Aa"})


def record(
    expense_id: str = "exp_20261104_aaa111",
    *,
    amount_k_idr: int = 103,
    recipient: str = "I Wayan Test",
    expense_date: date | None = date(2026, 11, 4),
    doc_status: DocStatus = DocStatus.BILL_ONLY,
    transfer_txn_id: str | None = None,
) -> ExpenseRecord:
    return ExpenseRecord(
        expense_id=expense_id,
        expense_date=expense_date,
        category_1=Category1.CONSTRUCTION,
        category_2=Category2.CONSTRUCTION_MATERIALS,
        description="cement and sand",
        recipient=recipient,
        amount_k_idr=amount_k_idr,
        amount_idr_exact=amount_k_idr * 1000,
        currency=Currency.IDR,
        original_amount=None,
        payment_method=PaymentMethod.BANK_TRANSFER,
        doc_status=doc_status,
        transfer_txn_id=transfer_txn_id,
        bill_photo_url=None,
        transfer_photo_url=None,
        review_status=ReviewStatus.AUTO_CONFIRMED,
    )


def match(incoming, document_type, existing, recipients):
    return find_match(incoming, document_type, existing, recipients)


# --- the transaction id is decisive ------------------------------------- #


def test_the_same_transaction_id_is_the_same_payment(recipients):
    """The case the Uncertainties sheet records: one payment, sent twice."""
    existing = [record(doc_status=DocStatus.TRANSFER_ONLY, transfer_txn_id="TRX-9981")]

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
            recipient="Someone Else Entirely",
            expense_date=date(2026, 1, 1),
            doc_status=DocStatus.TRANSFER_ONLY,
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
    existing = [record(doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(transfer_txn_id="TRX-1"), DocumentType.TRANSFER_RECEIPT, existing, recipients
    )

    assert result.kind is MatchKind.ENRICH
    assert result.expense is existing[0]
    assert "had a bill but no transfer" in result.reason


def test_a_bill_documents_the_transfer_it_matches(recipients):
    existing = [record(doc_status=DocStatus.TRANSFER_ONLY, transfer_txn_id="TRX-1")]

    result = match(make_expense(transfer_txn_id=None), DocumentType.BILL, existing, recipients)

    assert result.kind is MatchKind.ENRICH
    assert "had a transfer but no bill" in result.reason


def test_a_bill_paid_a_few_days_later_still_matches(recipients):
    existing = [record(expense_date=date(2026, 11, 1), doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(document_date="2026-11-06", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


def test_a_payment_long_after_the_bill_is_treated_as_separate(recipients):
    existing = [record(expense_date=date(2026, 9, 1), doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(document_date="2026-11-04", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


# --- truncated and aliased names --------------------------------------- #


def test_a_name_truncated_by_the_bank_app_matches_the_full_one(recipients):
    existing = [record(recipient="Recipient Two Example Aaa Bbbb", doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(recipient="Recipient Two Example Aaa", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


def test_a_known_misspelling_matches_through_the_alias_file(recipients):
    existing = [record(recipient="Recipient One Example Aa", doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(recipient="Recipient One Example Ab", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ENRICH


def test_two_different_people_are_not_merged(recipients):
    existing = [record(recipient="I Wayan Test", doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(recipient="I Kadek Invented", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


def test_a_short_shared_given_name_is_not_enough_to_match(recipients):
    """ "Ni Wayan" starts many Balinese names and must not merge them."""
    existing = [record(recipient="Ni Wayan", doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(recipient="Ni Wayan Example", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


def test_two_payments_with_no_recorded_recipient_are_not_assumed_equal(recipients):
    """The old sheet has 13 rows whose recipient is just "?"."""
    existing = [record(recipient="?", doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(recipient="?", transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.NEW


# --- the cases that need a person -------------------------------------- #


def test_two_identical_unpaid_bills_mean_the_receipt_is_ambiguous(recipients):
    existing = [
        record("exp_a", doc_status=DocStatus.BILL_ONLY),
        record("exp_b", doc_status=DocStatus.BILL_ONLY),
    ]

    result = match(
        make_expense(transfer_txn_id="TRX-1"), DocumentType.TRANSFER_RECEIPT, existing, recipients
    )

    assert result.kind is MatchKind.ASK
    assert len(result.candidates) == 2


def test_a_second_receipt_for_a_settled_expense_is_a_question(recipients):
    """An instalment and a payment documented twice look identical from here."""
    existing = [record(doc_status=DocStatus.BILL_AND_TRANSFER, transfer_txn_id="TRX-EARLIER")]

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
    existing = [record(doc_status=DocStatus.BILL_ONLY)]

    result = match(make_expense(transfer_txn_id=None), DocumentType.BILL, existing, recipients)

    assert result.kind is MatchKind.ASK
    assert "second identical purchase" in result.reason


def test_an_amount_close_but_not_equal_is_a_question(recipients):
    existing = [record(amount_k_idr=104, doc_status=DocStatus.BILL_ONLY)]

    result = match(
        make_expense(amount=102_500.0, transfer_txn_id="TRX-1"),
        DocumentType.TRANSFER_RECEIPT,
        existing,
        recipients,
    )

    assert result.kind is MatchKind.ASK
    assert "not equal" in result.reason


def test_a_clearly_different_amount_is_simply_a_new_expense(recipients):
    existing = [record(amount_k_idr=4_512, doc_status=DocStatus.BILL_ONLY)]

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
