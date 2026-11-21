"""What the sender said, held against what the photo shows (stage C).

The captions here are the real ones from the group: four bills with their
figures (335), the transfer that paid them (337), and a 7,000,000 transfer
divided between two kinds of wages (84). Reconcile is deterministic, so most of
this is tested on the function alone; the pipeline tests show what each
outcome comes to in the books and in the group.
"""

import pytest

from hari_lari_expense_tracking.brief import Relation, Role, SpeechAct
from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.reconcile import (
    MAY_NEED_DIVIDING,
    Finding,
    Kind,
    Standing,
    figure,
    reconcile,
)
from hari_lari_expense_tracking.reporting import what_to_reply
from hari_lari_expense_tracking.schema import Action, Currency, DocumentType

from .conftest import (
    GROUP_CHAT_ID,
    TODAY,
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)
from .test_per_bill import four_bills
from .test_splitting import a_combined_wage_transfer, build, reads_the_share, rows, send

THRESHOLD = 0.75


def caption(*items, **changes):
    return make_brief(speech_act=SpeechAct.NEW_DOCUMENTS, intent=None, items=list(items), **changes)


def materials(amount: int, **kwargs):
    return item(amount, "building materials", role=Role.BILL, **kwargs)


FOUR_BILLS = caption(
    materials(286_000),
    materials(30_000),
    materials(56_000),
    item(59_200, "laundry", role=Role.BILL),
    declared_count=4,
    stated_date=TODAY.isoformat(),
)

TRANSFER_CAPTION = caption(
    item(59_200, "laundry", role=Role.BILL),
    materials(372_000, count=3),
    relation=Relation.REIMBURSES_THESE,
)

WAGES = caption(
    item(3_500_000, "kitchen worker", role=Role.BILL),
    item(3_500_000, "construction worker", role=Role.BILL),
)


def a_transfer(amount: float = 430_800, **overrides):
    expense = make_expense(
        amount=amount,
        recipient="DNID YUDXXXXX",
        description="reimbursement for laundry and building materials",
        document_date=TODAY.isoformat(),
    )
    return make_result(expense=expense, document_type=DocumentType.TRANSFER_RECEIPT, **overrides)


def amounts(result) -> list[float]:
    return [document.amount for document in result.classification.expenses]


def kinds(result) -> list[tuple[Kind, Standing]]:
    return [(finding.kind, finding.standing) for finding in result.findings]


# --- figures as the group writes them -------------------------------------- #


@pytest.mark.parametrize(
    ("idr", "written"),
    [
        (286_000, "286k"),
        (59_200, "59.2k"),
        (431_750, "431.75k"),
        (3_500_000, "3.5jt"),
        (7_000_000, "7jt"),
        (1_086_000, "1,086k"),
    ],
)
def test_figures_are_written_the_way_the_group_writes_them(idr, written):
    assert figure(idr) == written


# --- bills: the stated figure wins ---------------------------------------- #


def test_four_bills_as_stated_comply():
    result = reconcile(FOUR_BILLS, four_bills().classification, THRESHOLD)

    assert result.standing is Standing.COMPLIES
    assert amounts(result) == [286_000, 30_000, 56_000, 59_200]


def test_a_bill_read_differently_takes_the_stated_figure_and_says_so_on_the_row():
    """The 2nd bill reads 50k; the sender said 30k. Theirs is filed, the photo's is noted."""
    read = four_bills((286_000, 50_000, 56_000, 59_200)).classification

    result = reconcile(FOUR_BILLS, read, THRESHOLD)

    assert result.standing is Standing.MINOR
    assert amounts(result) == [286_000, 30_000, 56_000, 59_200]
    [finding] = result.findings
    assert finding.kind is Kind.AMOUNT
    assert finding.said == "You said 30k for the 2nd bill (Toko Bangunan); the photo reads 50k."
    second = result.classification.expenses[1]
    assert second.caption_note == "the photo reads 50,000; the caption says 30,000"


def test_figures_in_another_order_meet_the_bills_they_agree_with():
    read = four_bills((56_000, 286_000, 30_000, 59_200)).classification

    result = reconcile(FOUR_BILLS, read, THRESHOLD)

    assert result.standing is Standing.COMPLIES
    assert amounts(result) == [56_000, 286_000, 30_000, 59_200], "nothing rewritten"


def test_a_figure_within_its_rounding_keeps_the_exact_reading():
    brief = caption(materials(286_000))
    read = make_result(expense=make_expense(amount=285_500), document_type=DocumentType.BILL)

    result = reconcile(brief, read.classification, THRESHOLD)

    assert result.standing is Standing.COMPLIES
    assert amounts(result) == [285_500]


def test_a_total_listed_among_the_figures_is_not_a_bill():
    brief = caption(materials(286_000), materials(30_000), materials(56_000), item(372_000))
    read = four_bills((286_000, 30_000, 56_000, 59_200)).classification
    read = read.model_copy(update={"documents": read.documents[:3]})

    result = reconcile(brief, read, THRESHOLD)

    assert result.standing is Standing.COMPLIES


def test_a_stated_date_that_differs_is_noted():
    brief = caption(stated_date="2026-11-15")
    read = make_result(
        expense=make_expense(document_date="2026-11-12"), document_type=DocumentType.BILL
    )

    result = reconcile(brief, read.classification, THRESHOLD)

    assert kinds(result) == [(Kind.DATE, Standing.MINOR)]
    note = result.classification.expense.caption_note
    assert note == "the document is dated 2026-11-12; the caption says 2026-11-15"


# --- bills: what no stated value settles ----------------------------------- #


def test_four_bills_declared_and_one_read_is_a_conflict_naming_both():
    """The reading of the day: one 431,700 document, in doubt."""
    read = make_result(
        expense=make_expense(amount=431_700, recipient=None),
        document_type=DocumentType.BILL,
        confidence=0.55,
        amount_in_doubt=True,
    ).classification

    result = reconcile(FOUR_BILLS, read, THRESHOLD)

    assert result.standing is Standing.CONFLICT
    assert [f.kind for f in result.conflicts] == [Kind.COUNT], "the count, not the doubt"
    assert result.why == "You said 4 bills; I can read 1: 431.7k"
    assert result.conflicts[0].stated == (286_000, 30_000, 56_000, 59_200)


def test_several_figures_for_a_photo_read_as_one_bill_is_a_conflict():
    brief = caption(materials(286_000), materials(30_000), item(59_200, "laundry", role=Role.BILL))
    read = make_result(expense=make_expense(amount=375_200), document_type=DocumentType.BILL)

    result = reconcile(brief, read.classification, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.FIGURES]
    assert result.why == (
        "You listed 3 figures (286k, 30k and 59.2k, 375.2k together); I read one bill of 375.2k"
    )


def test_a_figure_no_bill_comes_to_is_a_conflict_rather_than_a_guess():
    brief = caption(item(59_200, "laundry", role=Role.BILL))
    read = four_bills((286_000, 30_000, 56_000, 61_000)).classification

    result = reconcile(brief, read, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.FIGURES]
    assert result.why.startswith("You said 59.2k for the laundry; none of the 4 bills")
    assert amounts(result) == [286_000, 30_000, 56_000, 61_000], "no bill rewritten"


def test_a_total_for_several_bills_vouches_for_them_when_it_adds_up():
    brief = caption(materials(372_000, count=3))
    read = four_bills().classification
    read = read.model_copy(update={"documents": read.documents[:3], "confidence": 0.5})

    result = reconcile(brief, read, THRESHOLD)

    assert result.standing is Standing.MINOR, "low confidence noted, not asked"
    assert kinds(result) == [(Kind.UNSURE, Standing.MINOR)]


def test_a_total_for_several_bills_that_does_not_add_up_is_a_conflict():
    brief = caption(materials(380_000, count=3))
    read = four_bills().classification
    read = read.model_copy(update={"documents": read.documents[:3]})

    result = reconcile(brief, read, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.TOTAL]
    assert "You said the bills come to 380k; the 3 I read add up to 372k" in result.why


# --- the reading's own doubts, as a fallback ------------------------------- #


def test_with_nothing_stated_low_confidence_still_asks():
    read = make_result(confidence=0.55).classification

    result = reconcile(None, read, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.UNSURE]
    assert "confidence 0.55 is below 0.75" in result.why


def test_with_nothing_stated_a_doubtful_total_asks_and_says_what_was_read():
    read = make_result(
        document_type=DocumentType.BILL, amount_in_doubt=True, confidence=0.6
    ).classification

    result = reconcile(caption(), read, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.UNREADABLE], "one question, not two"
    assert result.why.endswith("I read 102.5k")


def test_a_caption_agreeing_with_a_doubtful_total_settles_it():
    read = make_result(
        document_type=DocumentType.BILL, amount_in_doubt=True, confidence=0.6
    ).classification

    result = reconcile(caption(materials(102_500)), read, THRESHOLD)

    assert result.standing is Standing.MINOR
    assert kinds(result) == [(Kind.UNREADABLE, Standing.MINOR)]


def test_a_count_alone_does_not_vouch_for_the_figures():
    read = four_bills().classification.model_copy(update={"confidence": 0.5})

    result = reconcile(caption(declared_count=4), read, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.UNSURE]


@pytest.mark.parametrize("speech_act", [SpeechAct.ANSWER, SpeechAct.CORRECTION, SpeechAct.CHATTER])
def test_a_caption_that_is_about_another_receipt_claims_nothing_about_this_one(speech_act):
    brief = make_brief(speech_act=speech_act, items=[item(30_000)])
    read = make_result(document_type=DocumentType.BILL).classification

    assert reconcile(brief, read, THRESHOLD).standing is Standing.COMPLIES


def test_a_document_in_another_currency_is_left_to_matching():
    read = make_result(
        expense=make_expense(currency=Currency.EUR, amount=40.0), document_type=DocumentType.BILL
    ).classification

    result = reconcile(caption(materials(30_000)), read, THRESHOLD)

    assert result.standing is Standing.COMPLIES
    assert amounts(result) == [40.0]


# --- a transfer: the bank's figure stands --------------------------------- #


def test_bills_adding_up_to_the_transfer_within_rounding_vouch_for_it():
    """431,200 of bills against a 430,800 transfer, read that day as in doubt."""
    read = a_transfer(confidence=0.6, amount_in_doubt=True).classification

    result = reconcile(TRANSFER_CAPTION, read, THRESHOLD)

    assert result.standing is Standing.MINOR
    assert kinds(result) == [(Kind.UNREADABLE, Standing.MINOR)]
    assert amounts(result) == [430_800]


def test_bills_that_do_not_add_up_to_the_transfer_are_noted_and_left_to_matching():
    brief = caption(item(59_200, "laundry", role=Role.BILL), relation=Relation.REIMBURSES_THESE)

    result = reconcile(brief, a_transfer().classification, THRESHOLD)

    assert kinds(result) == [(Kind.TRANSFER, Standing.MINOR)]
    assert amounts(result) == [430_800], "the bank printed what was sent"
    assert result.classification.expense.caption_note == (
        "the caption's bills add to 59,200; the transfer is 430,800"
    )


def test_a_stated_transfer_figure_that_differs_does_not_change_the_printed_one():
    brief = caption(item(400_000, role=Role.TRANSFER))

    result = reconcile(brief, a_transfer().classification, THRESHOLD)

    assert kinds(result) == [(Kind.TRANSFER, Standing.MINOR)]
    assert amounts(result) == [430_800]


# --- one payment covering two kinds of expense ----------------------------- #


def test_shares_the_caption_gives_divide_the_payment():
    read = a_combined_wage_transfer(confidence=0.98).classification

    result = reconcile(WAGES, read, THRESHOLD)

    assert result.standing is Standing.MINOR
    assert [(p.amount_idr, p.what) for p in result.division] == [
        (3_500_000, "kitchen worker"),
        (3_500_000, "construction worker"),
    ]


@pytest.mark.parametrize("role", [Role.TRANSFER, Role.UNKNOWN])
def test_shares_marked_as_money_sent_still_divide_the_payment(role):
    """How the model read message 84's caption live: both wages as 'transfer'."""
    brief = caption(
        item(3_500_000, "kitchen worker", role=role),
        item(3_500_000, "construction worker", role=role),
    )

    result = reconcile(brief, a_combined_wage_transfer(confidence=0.98).classification, THRESHOLD)

    assert [p.amount_idr for p in result.division] == [3_500_000, 3_500_000]


def test_a_stated_total_beside_the_shares_is_not_a_share():
    brief = caption(
        item(7_000_000, "wages", role=Role.TRANSFER),
        item(3_500_000, "kitchen worker", role=Role.BILL),
        item(3_500_000, "construction worker", role=Role.BILL),
    )

    result = reconcile(brief, a_combined_wage_transfer(confidence=0.98).classification, THRESHOLD)

    assert [p.what for p in result.division] == ["kitchen worker", "construction worker"]


def test_shares_that_do_not_add_up_are_a_conflict_naming_them():
    brief = caption(
        item(3_500_000, "kitchen worker", role=Role.BILL),
        item(3_000_000, "construction worker", role=Role.BILL),
    )

    result = reconcile(brief, a_combined_wage_transfer(confidence=0.98).classification, THRESHOLD)

    assert [f.kind for f in result.conflicts] == [Kind.DIVISION]
    assert result.why.startswith(
        "You divided this 7jt payment as 3.5jt for kitchen worker and 3jt for construction worker"
    )
    assert "short by" in result.why


def test_figures_for_the_bills_a_transfer_repays_are_not_a_division():
    brief = WAGES.model_copy(update={"relation": Relation.REIMBURSES_THESE})

    result = reconcile(brief, a_combined_wage_transfer(confidence=0.98).classification, THRESHOLD)

    assert result.division == ()
    assert result.comment == "", "its bills carry the categories"


def test_without_shares_the_payment_is_filed_whole_with_a_note_on_its_row():
    result = reconcile(None, a_combined_wage_transfer(confidence=0.98).classification, THRESHOLD)

    assert result.standing is Standing.MINOR
    assert result.comment.startswith(MAY_NEED_DIVIDING)


def test_figures_without_the_flag_are_not_taken_for_a_division():
    read = a_combined_wage_transfer(confidence=0.98).classification
    read = read.model_copy(update={"covers_several": False})

    result = reconcile(WAGES, read, THRESHOLD)

    assert result.division == ()
    assert result.standing is Standing.COMPLIES, "the figures add up to the transfer"


# --- what the group is asked ------------------------------------------------ #


def conflict(kind: Kind, stated=()) -> Finding:
    return Finding(kind, Standing.CONFLICT, "x", stated=tuple(stated))


def test_a_count_question_asks_for_the_totals_with_the_sender_s_own_figures():
    reply = what_to_reply(
        make_result(document_type=DocumentType.BILL).classification,
        findings=[conflict(Kind.COUNT, (286_000, 30_000, 56_000, 59_200))],
    )

    assert reply == (
        "Reply 'ok' to file the bill as I read it, or with every bill's total in the order "
        "they appear, for example '286k, 30k, 56k, 59.2k'."
    )


def test_a_doubtful_total_question_names_the_figure_to_confirm():
    reply = what_to_reply(
        make_result(document_type=DocumentType.BILL).classification,
        findings=[conflict(Kind.UNREADABLE)],
    )

    assert reply == "Reply 'ok' if 102.5k is right, or with the correct total in IDR."


def test_only_a_question_about_the_reading_offers_to_divide_a_mixed_payment():
    """337 was asked about the bills it may repay, and was offered a division by category."""
    mixed = a_combined_wage_transfer().classification

    assert "divide" in what_to_reply(mixed, findings=[conflict(Kind.UNSURE)])
    assert "divide" not in what_to_reply(mixed), "a question from matching or the bills waiting"


def test_an_unsure_reading_falls_back_on_the_usual_reply():
    verdict = make_result(document_type=DocumentType.BILL).classification

    assert what_to_reply(verdict, findings=[conflict(Kind.UNSURE)]) == what_to_reply(verdict)


# --- through the pipeline -------------------------------------------------- #


async def test_the_stated_figure_is_filed_and_the_photo_s_written_beside_it(
    telegram, settings, stores
):
    classifier = FakeClassifier(four_bills((286_000, 50_000, 56_000, 59_200)))
    pipeline = build(
        telegram, settings, stores, classifier, FakeUnderstander(captions=[FOUR_BILLS])
    )

    outcome = await send(pipeline, message_id=335, with_photo=True, caption="four bills ...")

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == []
    filed = rows(settings)
    assert [row["amount_k_idr"] for row in filed] == [286, 30, 56, 60]
    assert "caption used: the photo reads 50,000; the caption says 30,000" in filed[1]["comment"]
    # An answer or a replay starts from the reading in the log, so it holds theirs too.
    [logged] = [r for r in await stores[0].recent(GROUP_CHAT_ID, 5) if r.classification]
    assert logged.classification["documents"][1]["amount"] == 30_000


async def test_a_count_conflict_is_asked_about_in_its_own_terms(telegram, settings, stores):
    read = make_result(
        expense=make_expense(amount=431_700, recipient=None),
        document_type=DocumentType.BILL,
        confidence=0.55,
        amount_in_doubt=True,
        note="One bill of 431,700, total written over.",
    )
    pipeline = build(
        telegram, settings, stores, FakeClassifier(read), FakeUnderstander(captions=[FOUR_BILLS])
    )

    outcome = await send(pipeline, message_id=335, with_photo=True, caption="four bills ...")

    assert outcome.action is Action.ASKED_HUMAN
    assert outcome.detail == "You said 4 bills; I can read 1: 431.7k"
    [asked] = telegram.texts_to(GROUP_CHAT_ID)
    assert asked.startswith("You said 4 bills; I can read 1: 431.7k.\n")
    assert "for example '286k, 30k, 56k, 59.2k'" in asked
    assert rows(settings) == []


async def test_a_transfer_the_caption_vouches_for_settles_its_bills_despite_the_doubt(
    telegram, settings, stores
):
    bills = FakeClassifier(four_bills())
    pipeline = build(
        telegram, settings, stores, bills, FakeUnderstander(captions=[FOUR_BILLS, TRANSFER_CAPTION])
    )
    await send(pipeline, message_id=335, with_photo=True, caption="four bills ...")
    pipeline._classify = FakeClassifier(a_transfer(confidence=0.6, amount_in_doubt=True))

    outcome = await send(pipeline, message_id=337, with_photo=True, caption="reim ...")

    assert outcome.action is Action.SETTLED_MANY
    assert telegram.texts_to(GROUP_CHAT_ID) == []
    assert all(row["transfer_sent"] for row in rows(settings))


async def test_a_payment_the_caption_divides_is_divided_on_arrival(telegram, settings, stores):
    kitchen = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=1.0,
            recipient="DNID YUDXXXXX",
            category_1=Category1.OPERATIONS,
            category_2=Category2.STAFF_SALARY,
            description="kitchen worker wages",
        ),
    )
    builder = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=1.0,
            recipient="DNID YUDXXXXX",
            category_1=Category1.CONSTRUCTION,
            category_2=Category2.CONSTRUCTION_LABOUR,
            description="construction worker wages",
        ),
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer(confidence=0.98)),
        FakeUnderstander(captions=[WAGES]),
    )
    shares = reads_the_share({"kitchen worker": kitchen, "construction worker": builder})
    whole = pipeline._classify

    async def first_whole_then_shares(image, caption, neighbours="", expected=""):
        reader = whole if not whole.calls else shares
        return await reader(image, caption, neighbours=neighbours, expected=expected)

    pipeline._classify = first_whole_then_shares

    outcome = await send(pipeline, message_id=84, with_photo=True, caption="3.5j and 3.5j")

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == [], "the caption already said how"
    filed = rows(settings)
    assert [(r["amount_k_idr"], r["category_2"]) for r in filed] == [
        (3_500, Category2.STAFF_SALARY.value),
        (3_500, Category2.CONSTRUCTION_LABOUR.value),
    ]
    assert all(r["comment"].startswith("one share of a divided payment") for r in filed)


async def test_a_division_that_cannot_read_its_shares_is_asked_about(telegram, settings, stores):
    calls = []

    async def only_the_whole(image, caption, neighbours="", expected=""):
        calls.append(caption)
        if len(calls) == 1:
            return a_combined_wage_transfer(confidence=0.98)
        raise RuntimeError("the model is down")

    pipeline = build(telegram, settings, stores, only_the_whole, FakeUnderstander(captions=[WAGES]))

    outcome = await send(pipeline, message_id=84, with_photo=True, caption="3.5j and 3.5j")

    assert outcome.action is Action.ASKED_HUMAN
    assert rows(settings) == []
    [asked] = telegram.texts_to(GROUP_CHAT_ID)
    assert asked.startswith("The caption divides this payment, but I could not read the photo")
    assert "the rest for the other" in asked


async def test_a_mixed_payment_without_shares_is_filed_whole_and_says_so(
    telegram, settings, stores
):
    pipeline = build(
        telegram, settings, stores, FakeClassifier(a_combined_wage_transfer(confidence=0.98))
    )

    outcome = await send(pipeline, message_id=1, with_photo=True)

    assert outcome.action is Action.CREATED_EXPENSE
    [row] = rows(settings)
    assert MAY_NEED_DIVIDING in row["comment"]
