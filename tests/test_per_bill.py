"""Four bills photographed together are four rows, and the transfer that paid them settles all four.

Messages 335 and 337 of the staging group: a photo of three building-materials
bills (286k, 30k, 56k) and a laundry bill (59.2k), captioned with exactly that,
then a 430.8k transfer. The bot read the photo as one 431,700 bill, doubted it,
and asked about it three times.
"""

import pytest

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.classifier import ClassificationResult
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.prompt import build_instructions
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import Action, DocumentType
from hari_lari_expense_tracking.telegram import Update

from .conftest import TODAY, make_expense, make_result, make_update

CAPTION = (
    "Four bills.\n\nThree bills/expenses for building materials: 286k, 30k, and 56k.\n\n"
    "Laundry bill: 59.2k"
)
TRANSFER_CAPTION = (
    "Reimbursement transfer for\n\nLaundry bill 59,200\nThree building materials bills: 372,000"
)


def bill(amount: int, *, laundry: bool = False):
    return make_expense(
        recipient="Laundry" if laundry else "Toko Bangunan",
        amount=float(amount),
        description="laundry" if laundry else "building materials",
        category_1=Category1.OPERATIONS if laundry else Category1.CONSTRUCTION,
        category_2=(Category2.UTILITIES_SERVICES if laundry else Category2.CONSTRUCTION_MATERIALS),
        transfer_txn_id=None,
    )


def four_bills(amounts=(286_000, 30_000, 56_000, 59_200), **overrides) -> ClassificationResult:
    *materials, laundry = amounts
    first, *rest = [bill(a) for a in materials] + [bill(laundry, laundry=True)]
    base = make_result(
        expense=first,
        document_type=DocumentType.BILL,
        note="Four bills: 286,000, 30,000, 56,000 and 59,200.",
        confidence=0.9,
    )
    return ClassificationResult(
        base.classification.model_copy(update={"documents": [first, *rest]} | overrides), base.usage
    )


class Photos:
    def __init__(self, readings: dict[int, ClassificationResult]) -> None:
        self.readings = readings
        self.captions: list[str] = []
        self.current = 0

    async def __call__(self, image, caption, neighbours="", expected=""):
        self.captions.append(caption)
        return self.readings[self.current]


@pytest.fixture
def desk(telegram, settings, stores):
    messages, expenses = stores
    photos = Photos({335: four_bills()})
    pipeline = ExpensePipeline(
        telegram=telegram,
        message_log=messages,
        settings=settings,
        classifier=photos,
        expenses=expenses,
        recipients=RecipientBook(),
    )

    async def send(message_id: int, **kwargs):
        photos.current = message_id
        update = make_update(update_id=message_id, message_id=message_id, **kwargs)
        return await pipeline.handle(Update.model_validate(update))

    send.photos = photos
    send.pipeline = pipeline
    return send


async def test_four_bills_in_one_photo_are_four_rows(desk, stores):
    outcome = await desk(335, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.CREATED_EXPENSE
    rows = await stores[1].load_expenses()
    assert sorted(row.amount_k_idr for row in rows) == [30, 56, 60, 286]
    assert all(row.bill_sent and not row.transfer_sent for row in rows)
    assert all(row.expense_date == TODAY for row in rows)
    laundry = next(row for row in rows if row.amount_k_idr == 60)
    assert laundry.category_2 is Category2.UTILITIES_SERVICES, "each bill keeps its own category"


async def test_nothing_is_asked_when_every_bill_is_read(desk, telegram):
    await desk(335, with_photo=True, caption=CAPTION)

    assert not telegram.sent, "no question, and nothing to confirm either"


async def test_the_caption_reaches_the_reader_as_the_sender_wrote_it(desk):
    await desk(335, with_photo=True, caption=CAPTION)

    assert desk.photos.captions == [CAPTION]


async def test_a_photo_of_bills_asked_about_names_them_bills_not_orders(desk, telegram):
    desk.photos.readings[335] = four_bills(amount_in_doubt=True, confidence=0.5)

    outcome = await desk(335, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.ASKED_HUMAN
    question = telegram.sent[-1][1]
    assert "4 bills on this photo" in question
    assert "order" not in question.lower()


def test_the_prompt_asks_for_one_document_per_bill_in_any_photo():
    text = " ".join(build_instructions(TODAY).split())

    assert "Paper bills laid side by side" in text
    assert "its own total as `amount`" in text


# --- the caption wins ------------------------------------------------------ #


def with_caption_note(result: ClassificationResult, index: int, note: str) -> ClassificationResult:
    """The same reading, with the discrepancy noted on one document."""
    verdict = result.classification
    documents = verdict.expenses
    documents[index] = documents[index].model_copy(update={"caption_note": note})
    first, *rest = documents
    return ClassificationResult(
        verdict.model_copy(update={"documents": [first, *rest]}), result.usage
    )


async def test_a_caption_figure_that_disagrees_with_the_photo_goes_to_the_comment(desk, stores):
    """The photo's handwriting reads 50,000; the caption says 30,000, and the caption wins."""
    desk.photos.readings[335] = with_caption_note(
        four_bills(), 1, "the photo reads 50,000; the caption says 30,000"
    )

    outcome = await desk(335, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.CREATED_EXPENSE, "no question: the caption settled it"
    rows = {row.amount_k_idr: row for row in await stores[1].load_expenses()}
    assert sorted(rows) == [30, 56, 60, 286]
    assert "the photo reads 50,000; the caption says 30,000" in rows[30].comment
    assert rows[30].comment.startswith("caption used:")
    assert all(not rows[amount].comment for amount in (56, 60, 286)), "only the bill concerned"


async def test_a_caption_note_is_added_to_a_row_it_merges_into(desk, stores):
    """A transfer whose caption does not add up to it, merged into a bill already filed."""
    desk.photos.readings[335] = ClassificationResult(
        make_result(
            expense=bill(430_800),
            document_type=DocumentType.BILL,
            note="One bill.",
        ).classification,
        make_result().usage,
    )
    await desk(335, with_photo=True)
    transfer = make_result(
        expense=make_expense(
            recipient="DNID",
            amount=430_800.0,
            description="reimbursement",
            category_1=Category1.CONSTRUCTION,
            category_2=Category2.CONSTRUCTION_MATERIALS,
            caption_note="the caption's bills add to 431,200; the transfer is 430,800",
        ),
        document_type=DocumentType.TRANSFER_RECEIPT,
    )
    desk.photos.readings[337] = transfer

    await desk(337, with_photo=True, caption=TRANSFER_CAPTION)

    [row] = await stores[1].load_expenses()
    assert row.transfer_sent
    assert "the caption's bills add to 431,200" in row.comment


def test_the_prompt_makes_the_caption_win_and_sends_the_difference_to_the_row():
    text = " ".join(build_instructions(TODAY).split())

    assert "the caption wins over what you read off the photo" in text
    assert "do **not** set `amount_in_doubt`" in text
    assert "`caption_note`" in text
    assert "A transfer receipt is different" in text
    assert "trust the document over the caption when they disagree" not in text


# --- the transfer ---------------------------------------------------------- #


def the_430_8k_transfer(**overrides) -> ClassificationResult:
    return make_result(
        expense=make_expense(
            recipient="DNID YUDXXXXX",
            amount=430_800.0,
            description="laundry and building materials",
            category_1=Category1.CONSTRUCTION,
            category_2=Category2.CONSTRUCTION_MATERIALS,
            transfer_txn_id="9527120261115141605911TVA6556382700",
            caption_note="the caption's bills add to 431,200; the transfer is 430,800",
        ),
        document_type=DocumentType.TRANSFER_RECEIPT,
        confidence=0.9,
        **overrides,
    )


async def test_the_transfer_settles_all_four_bills_despite_the_400_rupiah_gap(
    desk, stores, telegram
):
    """431,200 of bills against a 430,800 transfer: the gap is rounding, not a question."""
    desk.photos.readings[337] = the_430_8k_transfer()
    await desk(335, with_photo=True, caption=CAPTION)

    outcome = await desk(337, with_photo=True, caption=TRANSFER_CAPTION)

    assert outcome.action is Action.SETTLED_MANY, outcome.detail
    rows = await stores[1].load_expenses()
    assert sorted(row.amount_k_idr for row in rows) == [30, 56, 60, 286]
    assert all(row.bill_sent and row.transfer_sent for row in rows)
    assert all(row.reimbursed_to == "DNID YUDXXXXX" for row in rows)
    assert not telegram.sent, "nothing was asked"


async def test_the_gap_is_written_on_every_settled_row(desk, stores):
    desk.photos.readings[337] = the_430_8k_transfer()
    await desk(335, with_photo=True, caption=CAPTION)
    await desk(337, with_photo=True, caption=TRANSFER_CAPTION)

    for row in await stores[1].load_expenses():
        assert "4 bills total 432 k against a transfer of 430.8 k" in row.comment, row.comment


async def test_the_transfer_first_then_the_bills_settles_the_same(desk, stores):
    desk.photos.readings[337] = the_430_8k_transfer()
    await desk(337, with_photo=True, caption=TRANSFER_CAPTION)

    await desk(335, with_photo=True, caption=CAPTION)

    rows = await stores[1].load_expenses()
    assert sorted(row.amount_k_idr for row in rows) == [30, 56, 60, 286]
    assert all(row.bill_sent and row.transfer_sent for row in rows)
    assert all("4 bills total 432 k against a transfer of 430.8 k" in row.comment for row in rows)
