"""Tidying the categories the history was kept with.

Every mapping here was read off the sheet rather than guessed, so these tests
double as the record of what each old name was taken to mean. The rule that
matters most is the last one: a correction must never leave a row under a pair
the schema would reject, because that moves the problem instead of fixing it.
"""

import pytest

from hari_lari_expense_tracking.cleanup import (
    clean_recipient,
    clean_row,
    fix_for,
    recognised,
    strip_currency_aside,
)

HEADERS = [
    "Expense Category1",
    "Expense Category2",
    "Expense Category3",
    "Expense Documentation",
    "Recipient",
    "Reimbursed to",
]


def row(**values) -> dict[str, str]:
    return {header: values.get(header.lower().replace(" ", "_"), "") for header in HEADERS} | {
        "Expense Category1": values.get("c1", ""),
        "Expense Category2": values.get("c2", ""),
        "Expense Category3": values.get("c3", ""),
        "Expense Documentation": values.get("doc", ""),
        "Recipient": values.get("recipient", ""),
        "Reimbursed to": values.get("reimbursed_to", ""),
    }


@pytest.mark.parametrize(
    ("category_1", "category_2", "expected"),
    [
        ("Construction", "Salary", "Construction Labour"),
        ("Construction", "Payroll / Salary", "Construction Labour"),
        ("Construction", "Construction Works 1st Week", "Construction Labour"),
        ("Operations", "Salary", "Staff Salary"),
        ("Construction", "Equipment", "Tools & Equipment"),
        ("Construction", "Tools", "Tools & Equipment"),
        ("Construction", "Construction Tools", "Tools & Equipment"),
        ("Construction", "Electricity", "Utilities & Services"),
        ("Operations", "Utilities & services", "Utilities & Services"),
        ("Construction", "Construction Waste", "Waste Disposal"),
        ("Construction", "Kitchen Fit Out", "Bar/Kitchen Fit Out"),
        ("Construction", "Space FIt Out", "Space Fit Out"),
        ("Operations", "IT Tools/Services", "IT Tools & Services"),
        ("Marketing", "Tech", "IT Tools & Services"),
        ("Operations", "admin/office supplies", "Office & Admin"),
        ("Operations", "Direct Event Costs", "Events"),
        ("Marketing", "Content Creation", "Social Media"),
    ],
)
def test_each_old_category_name_maps_to_one_in_the_vocabulary(category_1, category_2, expected):
    fix = fix_for(category_1, category_2, "")

    assert fix is not None
    assert fix.category_2 == expected
    assert recognised(fix.category_1 or category_1, expected), "and the pair must be acceptable"


def test_a_category_that_only_repeated_the_first_level_becomes_uncategorised():
    assert fix_for("Construction", "Construction", "").category_2 == "Uncategorised"


def test_a_question_mark_with_nothing_to_go_on_becomes_uncategorised():
    assert fix_for("Construction", "??", "").category_2 == "Uncategorised"


def test_a_question_mark_is_read_from_the_documentation_where_it_can_be():
    """ "??" was used for anything, so the description is the only clue."""
    assert fix_for("Construction", "??", "Ro filter").category_2 == "Tools & Equipment"


def test_a_banner_filed_under_construction_moves_to_marketing():
    fix = fix_for("Construction", "??", "banner")

    assert fix.category_1 == "Marketing"
    assert fix.category_2 == "Marketing Materials"


def test_roof_material_keeps_its_detail():
    fix = fix_for("Construction", "Roof material", "")

    assert fix.category_2 == "Construction Materials"
    assert fix.category_3 == "Roofing"


def test_food_is_filed_as_supplies_with_the_detail():
    fix = fix_for("Operations", "Food", "focaccia")

    assert fix.category_2 == "Supplies"
    assert fix.category_3 == "Kitchen/Food"


def test_a_category_already_in_the_vocabulary_is_left_alone():
    assert fix_for("Operations", "Supplies", "") is None
    assert fix_for("Construction", "Construction Materials", "") is None


def test_an_oddity_with_no_mapping_is_left_alone_rather_than_guessed():
    """ "Construction Waste" is only mapped under Construction, by design.

    The same words under Operations might mean something else entirely, and a
    wrong category is harder to notice than a missing one, so the row keeps
    what it says and the command reports it for a person to decide.
    """
    cleaned = clean_row(5, row(c1="Operations", c2="Construction Waste"))

    assert not cleaned.was_changed
    assert cleaned.values["Expense Category2"] == "Construction Waste"
    assert not recognised("Operations", "Construction Waste"), "so it gets reported"


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("Ikea", "IKEA"),
        ("IKEA", "IKEA"),
        ("Tujuh Gagak Cv", "Tujuh Gagak CV"),
        ("Tujuh Gagak CV", "Tujuh Gagak CV"),
        ("I Kadek  Delta Surname", "I Kadek Delta Surname"),
        ("DnId Tonx Rudxxxxx", "DNID Tonx Rudxxxxx"),
        ("  Tokopedia ", "Tokopedia"),
    ],
)
def test_one_spelling_per_party(typed, expected):
    assert clean_recipient(typed) == expected


@pytest.mark.parametrize("typed", ["?", "??", "-", "n/a"])
def test_a_recipient_nobody_recorded_is_left_empty(typed):
    """Punctuation would otherwise read as a party of its own in a total."""
    assert clean_recipient(typed) == ""


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (
            "Domain www.harilari.com for two years (37.38 EUR)",
            "Domain www.harilari.com for two years",
        ),
        ("Rubble disposal fee", "Rubble disposal fee"),
        ("Lease (1 year)", "Lease (1 year)"),
        ("Laptop (899 USD)", "Laptop"),
    ],
)
def test_an_amount_in_another_currency_is_dropped(typed, expected):
    """The sheet totals rupiah, so a euro aside invites a false comparison."""
    assert strip_currency_aside(typed) == expected


def test_a_changed_row_records_what_moved():
    cleaned = clean_row(12, row(c1="Construction", c2="Salary", recipient="Ikea"))

    assert cleaned.was_changed
    moved = {(change.column, change.was, change.now) for change in cleaned.changes}
    assert ("Expense Category2", "Salary", "Construction Labour") in moved
    assert ("Recipient", "Ikea", "IKEA") in moved


def test_an_untouched_row_reports_no_changes():
    cleaned = clean_row(12, row(c1="Operations", c2="Supplies", recipient="Tokopedia"))

    assert not cleaned.was_changed
    assert cleaned.changes == []
