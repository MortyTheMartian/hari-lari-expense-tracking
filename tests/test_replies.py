"""Reading a typed answer, with amounts treated as the dangerous case.

A reply of "260" could mean 260 rupiah or the 260 thousand the bot was hinting
at. The two differ by a factor of a thousand, and the wrong one would sit in
the books unnoticed, so the parser refuses the ambiguous case instead of
picking the likelier reading.
"""

import pytest

from hari_lari_expense_tracking.replies import (
    Answer,
    parse_amount,
    parse_reply,
    what_went_wrong,
)


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("260000", 260_000),
        ("260.000", 260_000),
        ("260,000", 260_000),
        ("Rp 260.000", 260_000),
        ("rp260000", 260_000),
        ("IDR 260.000", 260_000),
        ("260000 IDR", 260_000),
        ("260.000 rp", 260_000),
        ("260k", 260_000),
        ("260 k", 260_000),
        ("260rb", 260_000),
        ("260 ribu", 260_000),
        ("2jt", 2_000_000),
        ("2,5jt", 2_500_000),
        ("2.5jt", 2_500_000),
        ("1 juta", 1_000_000),
        ("979712", 979_712),
        ("1.234.567", 1_234_567),
    ],
)
def test_the_ways_the_team_writes_an_amount(typed, expected):
    assert parse_amount(typed) == expected


@pytest.mark.parametrize("typed", ["260", "1", "999", "0"])
def test_an_amount_without_its_thousands_is_refused(typed):
    """Likelier is not good enough when being wrong is silent."""
    assert parse_amount(typed) is None


@pytest.mark.parametrize("typed", ["", "about 260k", "two hundred", "k", "260k each", "-"])
def test_anything_not_plainly_an_amount_is_refused(typed):
    assert parse_amount(typed) is None


def test_a_total_is_read_as_an_amount():
    reply = parse_reply("260000")

    assert reply.answer is Answer.AMOUNT
    assert reply.amount_idr == 260_000
    assert reply.is_usable


@pytest.mark.parametrize("typed", ["ok", "OK", "oke", "ya", "yes", "betul", "ok."])
def test_agreement_accepts_what_was_read(typed):
    assert parse_reply(typed).answer is Answer.CONFIRM


@pytest.mark.parametrize("typed", ["no", "tidak", "bukan", "ignore"])
def test_refusal_means_it_is_not_an_expense(typed):
    assert parse_reply(typed).answer is Answer.REJECT


@pytest.mark.parametrize("typed", ["alone", "sendiri", "separate"])
def test_alone_files_the_transfer_on_its_own(typed):
    assert parse_reply(typed).answer is Answer.ALONE


def test_skipping_is_understood_but_not_acted_on():
    reply = parse_reply("later")

    assert reply.answer is Answer.SKIP
    assert not reply.is_usable


def test_an_unreadable_answer_is_not_acted_on():
    reply = parse_reply("maybe around 260 something")

    assert reply.answer is Answer.UNCLEAR
    assert not reply.is_usable


def test_the_sentence_that_was_thrown_away():
    """Verbatim, from the group on 5 November 2026.

    People answer in sentences, not form fields. This was a complete, correct
    answer and the bot discarded it.
    """
    reply = parse_reply(
        "The Lunas/Restoware expense is 260k IDR for a kitchen knife. "
        "The total of the five bills are reimbursed by the single transfer."
    )

    assert reply.answer is Answer.AMOUNT
    assert reply.amount_idr == 260_000


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        ("it was 260.000 rupiah", 260_000),
        ("the invoice says Rp 2.875.000", 2_875_000),
        ("260k for the knife", 260_000),
        ("I think 1,5jt", 1_500_000),
    ],
)
def test_an_amount_is_found_inside_a_sentence(typed, expected):
    assert parse_reply(typed).amount_idr == expected


@pytest.mark.parametrize(
    ("typed", "ignored"),
    [
        ("the 2026 invoice is 260k", "a year"),
        ("I paid 2 bills of 130k", "a count"),
        ("at 12:24 we paid 260k", "a time"),
    ],
)
def test_a_figure_that_is_not_money_is_passed_over(typed, ignored):
    """A bare number under ten thousand needs a unit before it counts."""
    reply = parse_reply(typed)

    assert reply.answer is Answer.AMOUNT, ignored
    assert reply.amount_idr in (260_000, 130_000)


def test_two_figures_in_one_sentence_are_a_question_not_a_guess():
    reply = parse_reply("somewhere around 260k or 270k")

    assert reply.answer is Answer.UNCLEAR
    assert reply.candidates == (260_000, 270_000)
    assert "260,000 IDR or 270,000 IDR" in what_went_wrong(reply)


def test_conversation_with_no_figure_is_still_not_an_answer():
    for chatter in ("thanks!", "who paid this?", "ok so what now"):
        assert not parse_reply(chatter).is_usable


def test_a_refused_amount_is_explained_as_an_amount_problem():
    """The reply had digits in it, so the person was clearly trying to answer."""
    complaint = what_went_wrong(parse_reply("260"))

    assert "260" in complaint
    assert "260000 or 260k" in complaint


def test_a_reply_that_is_not_about_money_gets_the_general_explanation():
    complaint = what_went_wrong(parse_reply("what is this"))

    assert "total in IDR" in complaint


def test_skipping_is_acknowledged_rather_than_corrected():
    assert "Left as it is" in what_went_wrong(parse_reply("skip"))
