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
        "category_3": None,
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
    with pytest.raises(ValidationError, match="no document was extracted"):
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
    ("legacy", "category_1", "expected"),
    [
        ("Space FIt Out", Category1.CONSTRUCTION, Category2.SPACE_FIT_OUT),
        ("Construction Tools", Category1.CONSTRUCTION, Category2.TOOLS_EQUIPMENT),
        ("Tools", Category1.CONSTRUCTION, Category2.TOOLS_EQUIPMENT),
        ("Equipment", Category1.CONSTRUCTION, Category2.TOOLS_EQUIPMENT),
        ("Electricity", Category1.CONSTRUCTION, Category2.UTILITIES_SERVICES),
        ("Kitchen Fit Out", Category1.CONSTRUCTION, Category2.BAR_KITCHEN_FIT_OUT),
        ("Construction Waste", Category1.CONSTRUCTION, Category2.WASTE_DISPOSAL),
        ("??", Category1.CONSTRUCTION, Category2.UNCATEGORISED),
        ("Construction", Category1.CONSTRUCTION, Category2.UNCATEGORISED),
        ("admin/office supplies", Category1.OPERATIONS, Category2.OFFICE_ADMIN),
        ("Utilities & services", Category1.OPERATIONS, Category2.UTILITIES_SERVICES),
        ("Food", Category1.OPERATIONS, Category2.STAFF_EXPENSES),
        ("Direct Event Costs", Category1.OPERATIONS, Category2.EVENTS),
        ("Content Creation", Category1.MARKETING, Category2.SOCIAL_MEDIA),
        ("Lease", Category1.RENT, Category2.LEASE),
    ],
)
def test_legacy_spreadsheet_values_map_onto_the_current_vocabulary(legacy, category_1, expected):
    assert normalise_legacy_category_2(legacy, category_1) == expected


@pytest.mark.parametrize("legacy", ["Salary", "Staff Salary", "Payroll / Salary"])
def test_salary_means_the_build_crew_under_construction_and_staff_elsewhere(legacy):
    assert (
        normalise_legacy_category_2(legacy, Category1.CONSTRUCTION) == Category2.CONSTRUCTION_LABOUR
    )
    assert normalise_legacy_category_2(legacy, Category1.OPERATIONS) == Category2.STAFF_SALARY


def test_a_description_that_leaked_into_the_category_column_does_not_map():
    assert (
        normalise_legacy_category_2("Domain www.harilari.com for two years", Category1.MARKETING)
        is None
    )


def test_a_mapping_that_would_cross_top_level_categories_yields_nothing():
    assert normalise_legacy_category_2("Supplies", Category1.RENT) is None
