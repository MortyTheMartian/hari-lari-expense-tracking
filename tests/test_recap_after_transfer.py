"""A recap of nine bills sent right after the transfer that repaid them.

Messages 470 to 480 of the production group, 16 December 2026. A 4,867,950
transfer to the staff member who bought the kitchen ingredients was filed as an
expense of its own, and the photo after it listed the nine bills it repaid,
adding up to that transfer to the rupiah. Matched one bill at a time, the first
(504,500) was held against an unrelated 505 k transfer from a month before, and
the bot asked only about that. "The transfer (exp_...) was a bulk reimbursement
for all these" was read as a yes, which merged the 505 k and filed the other
eight beside the 4,868 k row: the batch counted twice. Each correction after
that was told no question was open, three times over.
"""

import pytest

from hari_lari_expense_tracking.brief import Intent, RefersTo, Relation, SpeechAct
from hari_lari_expense_tracking.categories import Category1, Category2, Category3
from hari_lari_expense_tracking.classifier import ClassificationResult
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import Action, DocumentType, PaymentMethod
from hari_lari_expense_tracking.telegram import Update

from .conftest import (
    GROUP_CHAT_ID,
    OWNER_CHAT_ID,
    FakeUnderstander,
    days_ago,
    make_brief,
    make_expense,
    make_result,
    make_update,
)

STAFF = "NI LUH EXAMPLE"
# The recap's nine bills, each with how many days before the transfer it was bought.
BILLS = [
    (504_500, 26),
    (150_500, 25),
    (2_495_300, 25),
    (231_100, 23),
    (158_500, 23),
    (82_500, 21),
    (422_500, 20),
    (429_250, 19),
    (393_800, 16),
]
TOTAL = sum(amount for amount, _ in BILLS)
CORRECTION = (
    "You made two mistakes:\n- the merge is wrong (unmerge the 505k expense from Bali Food "
    "industry PT)\n- you left the previously generated expense {transfer} untouched. This "
    "expense was supposed to be turned into 9 separate expenses (reimbursed in bulk)."
)


def kitchen(amount: float, **overrides):
    fields = {
        "amount": amount,
        "category_1": Category1.OPERATIONS,
        "category_2": Category2.SUPPLIES,
        "category_3": Category3.KITCHEN_FOOD,
        "description": "kitchen ingredients",
    }
    return make_expense(**(fields | overrides))


def old_transfer() -> ClassificationResult:
    """The 505 k paid to a supplier a month before, unrelated to the recap."""
    return make_result(
        expense=kitchen(
            505_000,
            recipient="BALI FOOD INDUSTRY PT",
            description="food ingredients",
            document_date=days_ago(32),
            transfer_txn_id="OLD-505",
        )
    )


def bulk_transfer() -> ClassificationResult:
    return make_result(expense=kitchen(TOTAL, recipient=STAFF, transfer_txn_id="BULK-4868"))


def recap() -> ClassificationResult:
    documents = [
        kitchen(
            amount,
            recipient=None,
            document_date=days_ago(age),
            payment_method=PaymentMethod.UNKNOWN,
            transfer_txn_id=None,
        )
        for amount, age in BILLS
    ]
    base = make_result(
        expense=documents[0],
        document_type=DocumentType.BILL,
        note=f"I counted 9 kitchen-ingredient bill entries, summing to {TOTAL:,}.",
        confidence=0.87,
    )
    return ClassificationResult(
        base.classification.model_copy(update={"documents": documents}), base.usage
    )


class Photos:
    def __init__(self) -> None:
        self.readings = {
            348: old_transfer(),
            460: bulk_transfer(),
            470: bulk_transfer(),
            471: recap(),
        }
        self.current = 0

    async def __call__(self, image, caption, neighbours="", expected=""):
        return self.readings[self.current]


@pytest.fixture
def group(telegram, settings, stores):
    photos = Photos()
    understander = FakeUnderstander()
    messages, expenses = stores
    pipeline = ExpensePipeline(
        telegram=telegram,
        message_log=messages,
        settings=settings,
        classifier=photos,
        expenses=expenses,
        recipients=RecipientBook(),
        understander=understander,
    )

    async def send(message_id: int, **kwargs):
        photos.current = message_id
        update = make_update(update_id=message_id, message_id=message_id, **kwargs)
        return await pipeline.handle(Update.model_validate(update))

    return send, understander, messages, expenses


def by_photo(rows, message_id: int, *, bill: bool) -> list:
    tail = f"/{message_id}"
    return [
        row
        for row in rows
        if ((row.bill_photo_url if bill else row.transfer_photo_url) or "").endswith(tail)
    ]


def naming(transfer: str, intent: Intent, about: int | None = None, **changes):
    return make_brief(
        speech_act=SpeechAct.ANSWER if intent is Intent.AGREES else SpeechAct.CORRECTION,
        intent=intent,
        about=about,
        refers_to=RefersTo(message_id=about, expense_id=transfer, description="the transfer"),
        relation=Relation.REIMBURSES_THESE,
        confidence=0.78,
        **changes,
    )


async def assert_settled_by_the_bulk_transfer(expenses, messages):
    rows = await expenses.load_expenses()
    bills = by_photo(rows, 471, bill=True)
    assert len(bills) == 9, [row.expense_id for row in bills]
    assert all(row.transfer_photo_url and row.transfer_photo_url.endswith("/470") for row in bills)
    assert all(row.reimbursed_to == STAFF for row in bills)
    assert not [row for row in rows if row.amount_k_idr == 4868], "the transfer's own row is gone"
    supplier = by_photo(rows, 348, bill=False)
    assert len(supplier) == 1 and not supplier[0].bill_sent, "the 505 k stays a transfer alone"
    assert supplier[0].description == "food ingredients"


async def test_a_recap_sent_after_its_transfer_takes_it_over_and_asks_nothing(group, telegram):
    send, _, messages, expenses = group
    await send(348, with_photo=True, caption="Food ingredients", sent_days_ago=32)
    first = await send(470, with_photo=True, caption="Kitchen ingredients")
    assert first.action is Action.CREATED_EXPENSE

    outcome = await send(471, with_photo=True, caption="Bill overview kitchen ingredients")

    assert outcome.action is Action.CREATED_EXPENSE, outcome.detail
    assert "settled by the earlier transfer" in outcome.detail
    assert not [r for r in messages._records() if r.action is Action.ASKED_HUMAN]
    await assert_settled_by_the_bulk_transfer(expenses, messages)


async def asked_about_the_old_transfer(send, expenses, telegram) -> str:
    """The question the bot really asked: the recap no longer next to its transfer."""
    await send(348, with_photo=True, caption="Food ingredients", sent_days_ago=32)
    await send(460, with_photo=True, caption="Kitchen ingredients")
    transfer = next(row for row in await expenses.load_expenses() if row.amount_k_idr == 4868)
    asked = await send(471, with_photo=True, caption="Bill overview kitchen ingredients")
    assert asked.action is Action.ASKED_HUMAN
    assert "is for exactly this amount and still has no bill" in asked.detail
    return transfer.expense_id


async def test_naming_the_transfer_that_paid_the_bills_settles_them_with_it(group, telegram):
    """Read as a yes, it merged the 505 k: the opposite of what was said."""
    send, understander, messages, expenses = group
    transfer = await asked_about_the_old_transfer(send, expenses, telegram)
    understander.readings = [naming(transfer, Intent.AGREES, about=471)]

    outcome = await send(
        473,
        text=f'The photo/transfer receipt ({transfer}) with "kitchen ingredients" was a bulk '
        "reimbursement for all these cooking supplies",
        reply_to=telegram.last_question_id,
    )

    assert outcome.action is Action.CREATED_EXPENSE, outcome.detail
    rows = await expenses.load_expenses()
    bills = by_photo(rows, 471, bill=True)
    assert len(bills) == 9 and all(row.transfer_photo_url.endswith("/460") for row in bills)
    assert not [row for row in rows if row.expense_id == transfer]
    supplier = by_photo(rows, 348, bill=False)
    assert len(supplier) == 1 and not supplier[0].bill_sent


async def test_a_transfer_named_for_bills_that_do_not_add_up_to_it_is_refused(group, telegram):
    send, understander, messages, expenses = group
    await asked_about_the_old_transfer(send, expenses, telegram)
    supplier = by_photo(await expenses.load_expenses(), 348, bill=False)[0]
    understander.readings = [naming(supplier.expense_id, Intent.CORRECTS_THE_READING, about=471)]

    outcome = await send(
        473, text=f"they were all paid by {supplier.expense_id}", reply_to=telegram.last_question_id
    )

    assert outcome.action is Action.ASKED_HUMAN, "asked again rather than settled"
    said = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert "come to 4873 k IDR" in said and "is 505 k IDR" in said, said
    assert not by_photo(await expenses.load_expenses(), 471, bill=True), "nothing filed"


async def test_a_yes_naming_an_expense_not_proposed_is_asked_again(group, telegram):
    send, understander, messages, expenses = group
    await asked_about_the_old_transfer(send, expenses, telegram)
    understander.readings = [naming("exp_20261101_abcdef", Intent.AGREES, about=471)]

    outcome = await send(
        473, text="yes it goes with exp_20261101_abcdef", reply_to=telegram.last_question_id
    )

    assert outcome.action is Action.ASKED_HUMAN
    assert "not what I proposed" in telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert not by_photo(await expenses.load_expenses(), 471, bill=True), "nothing filed"


async def test_a_transfer_one_bill_merges_into_is_not_also_taken_over_by_others(group, telegram):
    """83 k + 423 k come to the same 505 k; settling those with it deleted the merged row."""
    send, _, _, expenses = group
    await asked_about_the_old_transfer(send, expenses, telegram)

    await send(473, text="ok", reply_to=telegram.last_question_id)

    rows = await expenses.load_expenses()
    merged = by_photo(rows, 348, bill=False)
    assert len(merged) == 1 and merged[0].has_bill and merged[0].amount_k_idr == 505
    assert sum(row.amount_k_idr for row in by_photo(rows, 471, bill=True)) == 4873


async def filed_wrongly(send, understander, expenses, telegram) -> tuple[str, int, int]:
    """The books as the plain yes left them: the 505 k merged, the batch counted twice."""
    transfer = await asked_about_the_old_transfer(send, expenses, telegram)
    question = telegram.last_question_id
    await send(473, text="ok", reply_to=question)
    rows = await expenses.load_expenses()
    assert len(by_photo(rows, 471, bill=True)) == 9
    assert any(row.expense_id == transfer for row in rows)
    # FakeTelegram numbers what it sends from 501, owner notices included.
    done = max(
        index
        for index, (chat, text) in enumerate(telegram.sent)
        if chat == GROUP_CHAT_ID and text.startswith("Done")
    )
    return transfer, question, 501 + done


@pytest.mark.parametrize("reply_to", ["question", "confirmation"])
async def test_a_correction_under_what_the_bot_said_reopens_the_filed_receipt(
    group, telegram, reply_to
):
    send, understander, messages, expenses = group
    transfer, question, confirmation = await filed_wrongly(send, understander, expenses, telegram)
    understander.readings = [naming(transfer, Intent.CORRECTS_THE_READING)]

    outcome = await send(
        477,
        text=CORRECTION.format(transfer=transfer),
        reply_to=question if reply_to == "question" else confirmation,
    )

    assert outcome.action is Action.CREATED_EXPENSE, outcome.detail
    rows = await expenses.load_expenses()
    bills = by_photo(rows, 471, bill=True)
    assert len(bills) == 9 and all(row.transfer_photo_url.endswith("/460") for row in bills)
    assert not [row for row in rows if row.amount_k_idr == 4868]
    supplier = by_photo(rows, 348, bill=False)
    assert len(supplier) == 1 and not supplier[0].bill_sent, "the wrong merge is undone"
    assert supplier[0].description == "food ingredients"


async def test_a_correction_replying_to_nothing_says_which_photo_to_reply_to(group, telegram):
    send, understander, messages, expenses = group
    transfer, _, _ = await filed_wrongly(send, understander, expenses, telegram)
    understander.brief = naming(transfer, Intent.CORRECTS_THE_READING)

    await send(475, text=CORRECTION.format(transfer=transfer))

    said = telegram.texts_to(GROUP_CHAT_ID)[-1]
    assert f"To change {transfer}, reply to its photo" in said and "/460" in said, said


async def test_the_same_unusable_message_is_not_answered_the_same_way_twice(group, telegram):
    send, understander, messages, expenses = group
    understander.brief = make_brief(
        speech_act=SpeechAct.CORRECTION, intent=Intent.CORRECTS_THE_READING
    )

    for message_id in (475, 477, 479):
        await send(message_id, text="You made two mistakes: the merge of the expense is wrong")

    to_group = telegram.texts_to(GROUP_CHAT_ID)
    assert len(to_group) == 2, to_group
    assert "I have no question open" in to_group[0]
    assert "passed it to the owner" in to_group[1]
    assert any("You made two mistakes" in text for text in telegram.texts_to(OWNER_CHAT_ID))
