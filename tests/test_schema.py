import pytest
from pydantic import ValidationError

from hari_lari_expense_tracking.categories import (
    Category1,
    Category2,
    is_allowed_pair,
    normalise_legacy_category_2,
)
from hari_lari_expense_tracking.schema import (
    Classification,
    Currency,
    DocumentType,
    ExtractedExpense,
    MessageKind,
    PaymentMethod,
    round_up_to_k_idr,
)


@pytest.mark.parametrize(
    ("amount_idr", "expected_k"),
    [
        (102_500, 103),
        (100_000_000, 100_000),
        (1_000, 1),
        (1, 1),
        (0, 0),
        (999, 1),
        (1_001, 2),
        (35_000, 35),
    ],
)
def test_rupiah_always_rounds_up_to_the_next_thousand(amount_idr, expected_k):
    assert round_up_to_k_idr(amount_idr) == expected_k


def test_negative_rupiah_is_rejected():
    with pytest.raises(ValueError, match="must not be negative"):
        round_up_to_k_idr(-1)


def _expense(**overrides):
    fields = {
        "document_date": "2026-11-04",
        "category_1": Category1.CONSTRUCTION,
        "category_2": Category2.CONSTRUCTION_MATERIALS,
        "description": "cement and sand",
        "recipient": "I Wayan Test",
        "currency": Currency.IDR,
        "amount": 102_500.0,
        "payment_method": PaymentMethod.BANK_TRANSFER,
        "transfer_txn_id": "TRX-9981",
    }
    return ExtractedExpense(**(fields | overrides))


def test_amount_idr_is_exact_rupiah_for_idr_documents():
    assert _expense().amount_idr == 102_500


def test_amount_idr_is_absent_for_foreign_currency():
    godaddy = _expense(
        category_1=Category1.MARKETING,
        category_2=Category2.IT_SERVICES,
        currency=Currency.EUR,
        amount=37.38,
    )
    assert godaddy.amount_idr is None


def test_sub_category_must_belong_to_its_top_level_category():
    with pytest.raises(ValidationError, match="not a sub-category"):
        _expense(category_1=Category1.RENT, category_2=Category2.SUPPLIES)


def test_shared_sub_categories_are_allowed_everywhere():
    for category_1 in Category1:
        assert is_allowed_pair(category_1, Category2.UNCATEGORISED)
        assert is_allowed_pair(category_1, Category2.TRANSPORT)


def test_malformed_dates_are_rejected():
    with pytest.raises(ValidationError, match="YYYY-MM-DD"):
        _expense(document_date="04/11/2026")


def test_unreadable_date_is_allowed():
    assert _expense(document_date=None).parsed_date is None


def test_confidence_outside_the_unit_range_is_clamped():
    assert _classification(confidence=1.4).confidence == 1.0
    assert _classification(confidence=-0.2).confidence == 0.0


def _classification(**overrides):
    fields = {
        "kind": MessageKind.EXPENSE,
        "document_type": DocumentType.TRANSFER_RECEIPT,
        "confidence": 0.9,
        "note": "Bank transfer receipt with a visible total.",
        "expense": _expense(),
    }
    return Classification(**(fields | overrides))


def test_claiming_an_expense_without_extracting_one_is_rejected():
    with pytest.raises(ValidationError, match="no expense was extracted"):
        _classification(expense=None)


def test_chatter_needs_no_expense():
    chatter = _classification(
        kind=MessageKind.NOT_EXPENSE,
        document_type=DocumentType.NONE,
        note="A question about an earlier payment.",
        expense=None,
    )
    assert chatter.expense is None


@pytest.mark.parametrize(
    ("legacy", "expected"),
    [
        ("Payroll / Salary", Category2.STAFF_SALARY),
        ("Salary", Category2.STAFF_SALARY),
        ("Staff Salary", Category2.STAFF_SALARY),
        ("Space FIt Out", Category2.SPACE_FIT_OUT),
        ("Construction Tools", Category2.TOOLS_EQUIPMENT),
        ("Tools", Category2.TOOLS_EQUIPMENT),
        ("Equipment", Category2.TOOLS_EQUIPMENT),
        ("Electricity", Category2.UTILITIES_SERVICES),
        ("Kitchen Fit Out", Category2.BAR_KITCHEN_FIT_OUT),
        ("??", Category2.UNCATEGORISED),
        ("admin/office supplies", Category2.OFFICE_ADMIN),
    ],
)
def test_legacy_spreadsheet_values_map_onto_the_current_vocabulary(legacy, expected):
    assert normalise_legacy_category_2(legacy) == expected


def test_a_description_that_leaked_into_the_category_column_does_not_map():
    assert normalise_legacy_category_2("Domain www.harilari.com for two years") is None
