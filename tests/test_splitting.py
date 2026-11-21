"""Dividing one payment into the expenses it actually covered.

The case is a cafe that is also a building site. One transfer of 7,000,000
covered a kitchen worker's wages and a builder's, and filing it whole put the
builder under Operations: the construction budget understated by millions, and
nothing in the books to say so.

Splitting is the only correction that can change what the books say was spent,
so the arithmetic is what these tests are mostly about. A split that loses
500 k leaves no trace of the money and one that gains 500 k invents it, and
both are worse than asking again.
"""

import json

import pytest

from hari_lari_expense_tracking.brief import Intent, Part, Role
from hari_lari_expense_tracking.expenses import Share, divide
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import (
    Action,
    Category1,
    Category2,
    DocumentType,
    MessageKind,
)
from hari_lari_expense_tracking.telegram import Update

from .conftest import (
    GROUP_CHAT_ID,
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)

SEVEN_MILLION = 7_000_000


def part(amount: int | None, what: str) -> Part:
    return Part(amount_idr=amount, what=what)


# --- the arithmetic ------------------------------------------------------- #


def test_shares_that_add_up_are_accepted():
    shares, complaint = divide(
        SEVEN_MILLION, [part(4_000_000, "the kitchen worker"), part(3_000_000, "the builder")]
    )

    assert complaint == ""
    assert shares == [Share(4_000_000, "the kitchen worker"), Share(3_000_000, "the builder")]


def test_the_rest_is_worked_out_rather_than_typed():
    """ "1,5jt was the security guard, the rest is wages" is how people speak."""
    shares, complaint = divide(
        SEVEN_MILLION, [part(1_500_000, "the security guard"), part(None, "wages")]
    )

    assert complaint == ""
    assert shares == [Share(1_500_000, "the security guard"), Share(5_500_000, "wages")]


def test_the_rest_may_come_first():
    shares, complaint = divide(
        SEVEN_MILLION, [part(None, "wages"), part(1_500_000, "the security guard")]
    )

    assert complaint == ""
    assert [share.amount_idr for share in shares] == [5_500_000, 1_500_000]


def test_shares_that_fall_short_are_refused():
    """The 500 k that would have vanished without a trace."""
    shares, complaint = divide(
        SEVEN_MILLION, [part(4_000_000, "the kitchen worker"), part(2_500_000, "the builder")]
    )

    assert shares == []
    assert "short by 500.000 IDR" in complaint
    assert "7.000.000 IDR" in complaint, "and says what it was measured against"


def test_shares_that_overshoot_are_refused():
    shares, complaint = divide(
        SEVEN_MILLION, [part(4_000_000, "the kitchen worker"), part(4_000_000, "the builder")]
    )

    assert shares == []
    assert "over by 1.000.000 IDR" in complaint


def test_a_remainder_with_nothing_left_over_is_refused():
    shares, complaint = divide(
        SEVEN_MILLION, [part(7_000_000, "the kitchen worker"), part(None, "the builder")]
    )

    assert shares == []
    assert "nothing left over" in complaint


def test_two_remainders_cannot_be_worked_out():
    shares, complaint = divide(SEVEN_MILLION, [part(None, "wages"), part(None, "materials")])

    assert shares == []
    assert "Only one part can be the remainder" in complaint


def test_one_part_is_not_a_division():
    shares, complaint = divide(SEVEN_MILLION, [part(7_000_000, "wages")])

    assert shares == []
    assert "at least two parts" in complaint


@pytest.mark.parametrize("amount", [0, -1_000_000])
def test_a_share_of_nothing_is_refused(amount):
    shares, complaint = divide(SEVEN_MILLION, [part(amount, "the builder"), part(None, "wages")])

    assert shares == []
    assert "the builder" in complaint


def test_a_payment_may_be_divided_into_more_than_two():
    shares, complaint = divide(
        SEVEN_MILLION,
        [part(3_000_000, "the cook"), part(2_000_000, "the builder"), part(None, "the guard")],
    )

    assert complaint == ""
    assert [share.amount_idr for share in shares] == [3_000_000, 2_000_000, 2_000_000]


# --- through the pipeline ------------------------------------------------- #


async def send(pipeline, **kwargs):
    from .conftest import make_update

    return await pipeline.handle(Update.model_validate(make_update(**kwargs)))


def rows(settings) -> list[dict]:
    path = settings.data_dir / "expenses.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def a_combined_wage_transfer(confidence: float = 0.5):
    """The real one: 7,000,000 to a masked bank beneficiary, two workers.

    Held for a person by its confidence, which is what opens the question these
    tests answer. The flag alone no longer asks: see the first pipeline test.
    """
    return make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=SEVEN_MILLION,
            recipient="DNID YUDXXXXX",
            document_date="2026-10-28",
            category_1=Category1.OPERATIONS,
            category_2=Category2.UNCATEGORISED,
            description="wages for a kitchen worker and a construction worker",
        ),
        covers_several=True,
        confidence=confidence,
    )


def reads_the_share(classifier_by_share):
    """A classifier that answers according to which share it is asked about.

    Matched on the line naming the share, not on the caption as a whole: the
    caption also quotes the instruction, which names every share, so a looser
    match answered for the kitchen worker twice and the test passed a split
    that had put a builder's wages under Staff Salary.
    """

    class PerShare:
        def __init__(self) -> None:
            self.calls: list[tuple[bytes | None, str]] = []

        async def __call__(self, image, caption, neighbours="", expected=""):
            self.calls.append((image, caption))
            for marker, result in classifier_by_share.items():
                if f"IDR, for {marker}." in caption:
                    return result
            raise AssertionError(f"no reading prepared for {caption!r}")

    return PerShare()


def splits_into(*parts: Part) -> FakeUnderstander:
    """The model's reading of a division: one item per share, the rest left without a figure."""
    return FakeUnderstander(
        make_brief(
            intent=Intent.SPLITS_THE_EXPENSE,
            about=1,
            items=[
                item(p.amount_idr, p.what, role=Role.BILL, the_rest=p.amount_idr is None)
                for p in parts
            ],
            confidence=0.95,
            note="Divided between the two workers.",
        )
    )


def build(telegram, settings, stores, classifier, understander=None) -> ExpensePipeline:
    messages, expenses = stores
    return ExpensePipeline(
        telegram=telegram,
        message_log=messages,
        settings=settings,
        classifier=classifier,
        expenses=expenses,
        understander=understander if understander is not None else FakeUnderstander(),
    )


async def test_the_flag_alone_no_longer_holds_a_payment_back(telegram, settings, stores):
    """Asking on the classifier's flag held a bulk reimbursement while its bills waited.

    Reconcile divides it when the caption gives the shares (see
    `test_reconcile.py`). With no caption a confident reading is filed whole,
    and its row says it may need dividing.
    """
    pipeline = build(
        telegram, settings, stores, FakeClassifier(a_combined_wage_transfer(confidence=0.98))
    )

    outcome = await send(pipeline, message_id=1, with_photo=True)

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == []
    assert [row["amount_k_idr"] for row in rows(settings)] == [7_000]


async def test_a_doubtful_payment_covering_two_kinds_still_says_how_to_divide(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(a_combined_wage_transfer()))

    outcome = await send(pipeline, message_id=1, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN
    assert rows(settings) == []
    [asked] = telegram.texts_to(GROUP_CHAT_ID)
    assert "the rest for" in asked, "and says how to answer without demanding a form"


async def test_a_division_files_one_row_for_each_share(telegram, settings, stores):
    """Each share categorised on its own, which is the point of splitting."""
    kitchen = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=1.0,  # overwritten by the share, deliberately wrong here
            recipient="DNID YUDXXXXX",
            document_date="2026-10-28",
            category_1=Category1.OPERATIONS,
            category_2=Category2.STAFF_SALARY,
            description="kitchen worker's wages",
        ),
    )
    builder = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=1.0,
            recipient="DNID YUDXXXXX",
            document_date="2026-10-28",
            category_1=Category1.CONSTRUCTION,
            category_2=Category2.CONSTRUCTION_LABOUR,
            description="builder's wages",
        ),
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(4_000_000, "the kitchen worker"), part(None, "the builder")),
    )
    await send(pipeline, message_id=1, with_photo=True)
    pipeline._classify = reads_the_share({"the kitchen worker": kitchen, "the builder": builder})

    outcome = await send(
        pipeline, message_id=2, text="4jt for the kitchen worker, the rest for the builder"
    )

    assert outcome.action is Action.CREATED_EXPENSE
    filed = sorted(rows(settings), key=lambda row: -row["amount_k_idr"])
    assert [row["amount_k_idr"] for row in filed] == [4_000, 3_000], "the shares, not the reading"
    assert filed[0]["category_2"] == Category2.STAFF_SALARY.value
    assert filed[1]["category_2"] == Category2.CONSTRUCTION_LABOUR.value
    assert filed[1]["category_1"] == Category1.CONSTRUCTION.value, "the budget it belongs to"


async def test_a_division_after_a_cold_start_fetches_the_photo_again(telegram, settings, stores):
    """Cloud Run starts with an empty disk, and a split used to be refused there.

    The photo is fetched by the file_id the log kept, once for all the shares.
    """
    share = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(amount=1.0, recipient="DNID YUDXXXXX", document_date="2026-10-28"),
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(4_000_000, "the kitchen worker"), part(None, "the builder")),
    )
    await send(pipeline, message_id=1, with_photo=True)
    for photo in settings.photo_dir.glob("*.jpg"):
        photo.unlink()
    telegram.downloaded.clear()
    reading = reads_the_share({"the kitchen worker": share, "the builder": share})
    pipeline._classify = reading

    outcome = await send(pipeline, message_id=2, text="4jt kitchen, rest builder")

    assert outcome.action is Action.CREATED_EXPENSE, "not refused for want of a file"
    assert len(rows(settings)) == 2
    assert telegram.downloaded == ["large"], "fetched from Telegram, once for both shares"
    assert all(image == telegram.photo_bytes for image, _ in reading.calls)


async def test_a_division_with_the_photo_gone_everywhere_is_refused(telegram, settings, stores):
    """No file on disk and Telegram unreachable: nothing is filed, and it says so."""
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(4_000_000, "the kitchen worker"), part(None, "the builder")),
    )
    await send(pipeline, message_id=1, with_photo=True)
    for photo in settings.photo_dir.glob("*.jpg"):
        photo.unlink()

    async def unreachable(file_id: str) -> bytes:
        raise RuntimeError("telegram is down")

    telegram.download_photo = unreachable

    outcome = await send(pipeline, message_id=2, text="4jt kitchen, rest builder")

    assert outcome.action is Action.IGNORED
    assert rows(settings) == []
    assert "send the photo again" in telegram.texts_to(GROUP_CHAT_ID)[-1]


async def test_the_same_payment_sent_twice_is_recognised_not_asked_about_again(
    telegram, settings, stores
):
    """Forwarding the photo is how this one actually gets sent twice.

    The question used to be asked before the books were consulted, so a
    payment already divided was offered for dividing again -- and answering
    would have put the whole 7,000,000 in twice. Being asked about is itself
    what makes someone send a photo again, so these two meet constantly.
    """
    share = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(amount=1.0, recipient="DNID YUDXXXXX", document_date="2026-10-28"),
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(4_000_000, "the kitchen worker"), part(None, "the builder")),
    )
    await send(pipeline, message_id=1, with_photo=True)
    pipeline._classify = reads_the_share({"the kitchen worker": share, "the builder": share})
    await send(pipeline, message_id=2, text="4jt kitchen, rest builder")
    assert len(rows(settings)) == 2

    pipeline._classify = FakeClassifier(a_combined_wage_transfer(confidence=0.98))
    outcome = await send(pipeline, message_id=3, with_photo=True)

    assert outcome.action is Action.DUPLICATE_EXPENSE
    assert len(rows(settings)) == 2, "the money is in the books once"
    assert sum(row["amount_k_idr"] for row in rows(settings)) == SEVEN_MILLION / 1000


async def test_the_shares_still_add_up_to_the_receipt(telegram, settings, stores):
    """The property worth more than any of the categories."""
    one_share = make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(amount=1.0, recipient="DNID YUDXXXXX", document_date="2026-10-28"),
    )
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(2_000_000, "the guard"), part(1_500_000, "the cook"), part(None, "wages")),
    )
    await send(pipeline, message_id=1, with_photo=True)
    pipeline._classify = reads_the_share(
        {"the guard": one_share, "the cook": one_share, "wages": one_share}
    )

    await send(pipeline, message_id=2, text="2jt guard, 1,5jt cook, rest wages")

    assert sum(row["amount_k_idr"] for row in rows(settings)) == SEVEN_MILLION / 1000


async def test_a_division_that_does_not_add_up_files_nothing(telegram, settings, stores):
    """Half a payment in the books is worse than none of it."""
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(a_combined_wage_transfer()),
        splits_into(part(4_000_000, "the kitchen worker"), part(2_500_000, "the builder")),
    )
    await send(pipeline, message_id=1, with_photo=True)

    outcome = await send(pipeline, message_id=2, text="4jt kitchen, 2,5jt builder")

    assert outcome.action is Action.ASKED_HUMAN, "asked once more, as the follow-up"
    assert rows(settings) == [], "nothing at all, not the part that did add up"
    assert "short by 500.000 IDR" in telegram.texts_to(GROUP_CHAT_ID)[-1]


async def test_agreeing_files_the_payment_whole(telegram, settings, stores):
    """Dividing is offered, not imposed: some of these are one expense."""
    pipeline = build(telegram, settings, stores, FakeClassifier(a_combined_wage_transfer()))
    await send(pipeline, message_id=1, with_photo=True)

    outcome = await send(pipeline, message_id=2, text="ok")

    assert outcome.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [7_000]


async def test_a_bill_with_many_items_is_not_a_combined_payment(telegram, settings, stores):
    """A grocery bill with thirty lines is one expense under one category."""
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(
            make_result(
                kind=MessageKind.EXPENSE,
                document_type=DocumentType.BILL,
                expense=make_expense(amount=533_775, recipient="Toko 39"),
                confidence=0.95,
            )
        ),
    )

    outcome = await send(pipeline, message_id=1, with_photo=True)

    assert outcome.action is Action.CREATED_EXPENSE, "no question asked"
