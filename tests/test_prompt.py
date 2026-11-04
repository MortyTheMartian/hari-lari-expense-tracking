"""The prompt carries rules that exist because of specific failure modes.

These tests pin the rules down so a later edit cannot quietly drop one.
"""

from datetime import date

from hari_lari_expense_tracking.categories import ALLOWED_PAIRS, Category1, Category2
from hari_lari_expense_tracking.prompt import build_instructions


def flat(today: date | None = None) -> str:
    """The instructions with line wrapping collapsed, so phrases match across lines."""
    return " ".join(build_instructions(today).split())


def test_the_thousands_separator_rule_is_spelled_out_with_examples():
    """A dot read as a decimal point is a thousand-fold error, the worst one here."""
    instructions = flat()

    assert '"Rp 102.500" is 102500' in instructions
    assert '"Rp 1.450.000" is 1450000' in instructions
    assert "opposite of English" in instructions


def test_the_local_shorthand_for_millions_is_covered():
    """The existing sheet and the group both use "10j" for ten million rupiah."""
    assert '"10j"' in flat()


def test_dates_are_declared_day_first():
    instructions = flat()

    assert '"04/11/2026" is 4 November 2026' in instructions
    assert "Desember" in instructions, "Indonesian month names must be listed"


def test_the_payee_is_distinguished_from_the_sender():
    instructions = flat()

    assert "Penerima" in instructions
    assert "Pengirim" in instructions
    assert "Never report the sender as the recipient." in instructions


def test_truncated_names_are_to_be_copied_not_completed():
    """Bank apps cut names at about 24 characters; the sheet is full of them."""
    instructions = flat()

    assert "24 characters" in instructions
    assert "do not complete it" in instructions


def test_the_model_is_told_not_to_convert_currency():
    assert "Do not convert anything into IDR yourself" in flat()


def test_every_category_in_the_vocabulary_is_offered():
    instructions = flat()

    for category_2 in Category2:
        assert category_2.value in instructions, f"{category_2} is unreachable"
    for category_1 in Category1:
        assert category_1.value in instructions


def test_the_catalogue_only_offers_legal_pairs():
    instructions = build_instructions()

    for category_1, allowed in ALLOWED_PAIRS.items():
        line = next(
            row for row in instructions.splitlines() if row.startswith(f"- {category_1.value}: ")
        )
        offered = {part.strip() for part in line.split(": ", 1)[1].split(",")}
        assert offered == {c.value for c in allowed}


def test_indonesian_payroll_words_are_explained():
    instructions = flat()

    assert "Kasbon" in instructions, "an advance against wages, all over the history"
    assert "Gaji" in instructions


def test_uncertainty_is_preferred_over_a_guess():
    instructions = flat()

    assert "inconclusive" in instructions
    assert "rather than guessing" in instructions


def test_todays_date_is_given_so_a_misread_year_is_visible():
    assert "Today is 2026-11-04." in flat(date(2026, 11, 4))
