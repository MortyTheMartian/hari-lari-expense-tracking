"""Dividing a payment by parts of the whole: "half half", "evenly", "60/40".

Message 413 was a 6,322,581 transfer captioned "Salary split half half kitchen
worker and construction worker". The model understood it and said so in its
note, but a share could only be a figure or the rest, and no figure was
written, so it was filed whole under Construction Labour. Answering "split
half half" would have failed the same way.

A share given as a percent is a claim like a figure: kept only if the words
divide by proportion at all, and turned into rupiah by `divide` rather than
by the model.
"""

from datetime import date

import pytest

from hari_lari_expense_tracking.brief import Intent, Part, Role, SpeechAct
from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.expenses import divide
from hari_lari_expense_tracking.reconcile import Kind, reconcile
from hari_lari_expense_tracking.schema import Action, DocumentType, round_up_to_k_idr
from hari_lari_expense_tracking.understand import Conversation, checked, states_a_proportion

from .conftest import (
    GROUP_CHAT_ID,
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)
from .test_splitting import build, reads_the_share, rows, send

THE_TRANSFER = 6_322_581
CAPTION = "Salary split half half kitchen worker and construction worker"


def words(said: str) -> Conversation:
    return Conversation(said=said, has_photo=True, sent_on=date(2026, 11, 29))


def share(percent: float | None, what: str) -> Part:
    return Part(amount_idr=None, what=what, percent=percent)


def amounts(total: int, *parts: Part) -> list[int]:
    shares, complaint = divide(total, list(parts))
    assert complaint == ""
    return [s.amount_idr for s in shares]


# --- the arithmetic ------------------------------------------------------- #


def test_halves_add_up_to_the_transfer_in_rupiah_and_in_the_sheet():
    """Exact halves would be 3,162 k twice: 1 k more than was sent."""
    halves = amounts(THE_TRANSFER, share(50, "kitchen worker"), share(50, "construction worker"))

    assert halves == [3_161_000, 3_161_581]
    assert sum(halves) == THE_TRANSFER
    assert sum(round_up_to_k_idr(a) for a in halves) == round_up_to_k_idr(THE_TRANSFER)


def test_a_round_payment_halves_exactly():
    assert amounts(7_000_000, share(50, "cook"), share(50, "builder")) == [3_500_000, 3_500_000]


def test_thirds_written_as_33_33_are_all_of_it():
    thirds = amounts(1_000_000, share(33.33, "a"), share(33.33, "b"), share(33.33, "c"))

    assert thirds == [333_000, 333_000, 334_000]


def test_unequal_parts_and_a_part_with_the_rest():
    assert amounts(7_000_000, share(60, "kitchen"), share(40, "builder")) == [4_200_000, 2_800_000]
    assert amounts(7_000_000, share(None, "dapur"), share(50, "cook")) == [3_500_000, 3_500_000]


@pytest.mark.parametrize(
    ("parts", "complaint"),
    [
        ([share(60, "kitchen"), share(30, "builder")], "come to 90% of the payment"),
        ([share(100, "kitchen"), share(None, "builder")], "was given 100% of it"),
        ([share(70, "kitchen"), share(40, "x"), share(None, "y")], "already come to 110%"),
        (
            [share(50, "kitchen"), Part(amount_idr=3_000_000, what="builder")],
            "not some of each",
        ),
    ],
    ids=["short", "all-of-it-and-a-rest", "over-with-a-rest", "mixed-with-a-figure"],
)
def test_parts_that_cannot_be_right_are_refused(parts, complaint):
    shares, said = divide(7_000_000, parts)

    assert shares == []
    assert complaint in said


# --- holding the reading to the words ------------------------------------ #


@pytest.mark.parametrize(
    "said",
    [
        CAPTION,
        "split 50-50 kitchen and builder",
        "60/40 kitchen and builder",
        "70% kitchen, rest tukang",
        "split evenly",
        "bagi dua dapur dan tukang",
        "gaji sama rata",
        "setengah dapur setengah tukang",
    ],
)
def test_the_ways_the_group_divides_by_proportion(said):
    assert states_a_proportion(said)


@pytest.mark.parametrize(
    "said",
    ["kitchen worker and construction worker", "salary 28/11", "paid at 14:30", "2 bills, 3-4k"],
)
def test_dates_times_and_plain_words_are_not_proportions(said):
    assert not states_a_proportion(said)


def halves_as_read(**changes):
    return make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[
            item(None, "kitchen worker", role=Role.BILL, percent=50),
            item(None, "construction worker", role=Role.BILL, percent=50),
        ],
        **changes,
    )


def test_message_413_s_halves_survive_the_check():
    brief, doubts = checked(halves_as_read(), words(CAPTION))

    assert doubts == []
    assert [(i.percent, i.category_hint) for i in brief.items] == [
        (50, "kitchen worker"),
        (50, "construction worker"),
    ]


def test_a_proportion_the_words_do_not_state_is_dropped():
    said = "Salary kitchen worker and construction worker"

    brief, doubts = checked(halves_as_read(), words(said))

    assert brief.items == []
    assert doubts == ["dropped a share of 50%, which the message does not state"] * 2


def test_halves_the_model_worked_out_in_rupiah_are_dropped_and_the_percent_kept():
    read = make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[
            item(3_161_290, "kitchen worker", role=Role.BILL, percent=50),
            item(3_161_291, "construction worker", role=Role.BILL, percent=50),
        ],
    )

    brief, doubts = checked(read, words(CAPTION))

    assert [(i.amount_idr, i.percent) for i in brief.items] == [(None, 50), (None, 50)]
    assert len(doubts) == 2 and all("not written in the message" in d for d in doubts)


def test_a_figure_written_outranks_a_percent_beside_it():
    read = make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[
            item(3_500_000, "kitchen worker", role=Role.BILL, percent=50),
            item(None, "builder", role=Role.BILL, the_rest=True, percent=50),
        ],
    )

    brief, _ = checked(read, words("3.5j kitchen worker, half, rest builder"))

    assert [(i.amount_idr, i.percent, i.the_rest) for i in brief.items] == [
        (3_500_000, None, False),
        (None, None, True),
    ]


# --- the caption on the photo -------------------------------------------- #


def message_413(covers_several: bool = True, confidence: float = 0.98):
    return make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=THE_TRANSFER,
            recipient="DNID YUDXXXXXX",
            document_date="2026-11-28",
            category_1=Category1.CONSTRUCTION,
            category_2=Category2.CONSTRUCTION_LABOUR,
            description="wages for a kitchen worker and a construction worker",
        ),
        covers_several=covers_several,
        confidence=confidence,
    )


@pytest.mark.parametrize("covers_several", [True, False], ids=["flagged", "not-flagged"])
def test_halves_in_a_caption_divide_the_transfer(covers_several):
    """Dividing by proportion is a division whether or not the photo reader saw two kinds."""
    verdict = message_413(covers_several).classification

    result = reconcile(halves_as_read(), verdict, 0.75)

    assert [(p.percent, p.what) for p in result.division] == [
        (50, "kitchen worker"),
        (50, "construction worker"),
    ]
    assert "divided as the caption says: 50% for kitchen worker" in result.findings[0].said


def test_proportions_that_do_not_make_a_whole_are_asked_about():
    brief = make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[
            item(None, "kitchen", role=Role.BILL, percent=60),
            item(None, "builder", role=Role.BILL, percent=30),
        ],
    )

    result = reconcile(brief, message_413().classification, 0.75)

    assert [f.kind for f in result.conflicts] == [Kind.DIVISION]
    assert "come to 90% of the payment" in result.why


def shares_of_413():
    def reading(category_1, category_2, description):
        return make_result(
            document_type=DocumentType.TRANSFER_RECEIPT,
            expense=make_expense(
                amount=1.0,  # overwritten by the share
                recipient="DNID YUDXXXXXX",
                document_date="2026-11-28",
                category_1=category_1,
                category_2=category_2,
                description=description,
            ),
        )

    return reads_the_share(
        {
            "kitchen worker": reading(
                Category1.OPERATIONS, Category2.STAFF_SALARY, "kitchen worker wages"
            ),
            "construction worker": reading(
                Category1.CONSTRUCTION, Category2.CONSTRUCTION_LABOUR, "construction worker wages"
            ),
        }
    )


def filed_shares(settings) -> list[tuple[int, str]]:
    return [(row["amount_k_idr"], row["category_2"]) for row in rows(settings)]


async def test_message_413_is_filed_as_two_shares_without_a_question(telegram, settings, stores):
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(message_413()),
        FakeUnderstander(captions=[halves_as_read()]),
    )
    whole, shares = pipeline._classify, shares_of_413()

    async def first_whole_then_shares(image, caption, neighbours="", expected=""):
        reader = whole if not whole.calls else shares
        return await reader(image, caption, neighbours=neighbours, expected=expected)

    pipeline._classify = first_whole_then_shares

    outcome = await send(pipeline, message_id=413, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == [], "the caption already said how"
    assert filed_shares(settings) == [
        (3_161, Category2.STAFF_SALARY.value),
        (3_162, Category2.CONSTRUCTION_LABOUR.value),
    ]


# --- the answer to a question --------------------------------------------- #


async def test_answering_half_half_divides_the_payment(telegram, settings, stores):
    """The reply that would have been read as unclear and asked again."""
    answer = make_brief(
        intent=Intent.SPLITS_THE_EXPENSE,
        about=413,
        items=[
            item(None, "kitchen worker", role=Role.BILL, percent=50),
            item(None, "construction worker", role=Role.BILL, percent=50),
        ],
        confidence=0.95,
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(message_413(confidence=0.5)),
        FakeUnderstander(answer),
    )
    asked = await send(pipeline, message_id=413, with_photo=True)
    assert asked.action is Action.ASKED_HUMAN
    assert "'half each'" in telegram.texts_to(GROUP_CHAT_ID)[-1], "the question says it can"
    pipeline._classify = shares_of_413()

    outcome = await send(pipeline, message_id=418, text="split half half")

    assert outcome.action is Action.CREATED_EXPENSE
    assert filed_shares(settings) == [
        (3_161, Category2.STAFF_SALARY.value),
        (3_162, Category2.CONSTRUCTION_LABOUR.value),
    ]
