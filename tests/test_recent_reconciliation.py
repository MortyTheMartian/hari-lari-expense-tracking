"""A bill and its transfer arrive one after the other, and are paired that way.

The real case, staging group, 6 November: a transfer of 123 k to I WAYAN TEST
(msg 224), then a handwritten nota from UD. CIPTA KARYA for 123 k captioned
"Bill for I Wayan Test" (msg 226), whose date was read as 2022 instead of 2026.
The bill landed in a row of its own, four years from the transfer, and nothing
was asked. The user's follow-up text was dropped as well.

The rules under test: a document date far from the day it was sent is a
misreading and is dropped; the last few messages are the strongest evidence of
what pairs with what, in either order and in bulk; an uncertain pair is asked
about rather than filed twice; and a pair with nothing in common is still two
expenses.
"""

from datetime import date, timedelta

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.expenses import build_expense
from hari_lari_expense_tracking.recipients import RecipientBook
from hari_lari_expense_tracking.schema import Action, DocumentType

from .conftest import GROUP_CHAT_ID, TODAY, FakeClassifier, days_ago, make_expense, make_result
from .test_splitting import build, rows, send

NOTA = "Bill for I Wayan Test, 123k, building material"


def transfer(amount=123_000.0, **fields):
    defaults = {
        "recipient": "I WAYAN TEST",
        "description": "Building material",
        "document_date": days_ago(0),
        "transfer_txn_id": "TRX-224",
    }
    return make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(amount=amount, **(defaults | fields)),
    )


def bill(amount=123_000.0, **fields):
    defaults = {
        "recipient": "UD. CIPTA KARYA",
        "description": "Building material",
        "document_date": days_ago(0),
        "transfer_txn_id": None,
    }
    return make_result(
        document_type=DocumentType.BILL,
        expense=make_expense(amount=amount, **(defaults | fields)),
    )


async def sends(pipeline, result, message_id, **kwargs):
    pipeline._classify = FakeClassifier(result)
    return await send(pipeline, message_id=message_id, with_photo=True, **kwargs)


# --- the real case ------------------------------------------------------- #


async def test_a_bill_read_as_2022_pairs_with_the_transfer_instead_of_a_second_row(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(pipeline, bill(document_date="2022-11-06"), 226, caption=NOTA)

    assert outcome.action is Action.ENRICHED_EXPENSE
    [row] = rows(settings)
    assert row["bill_sent"] and row["transfer_sent"], "one row holding both documents"
    assert row["expense_date"] == TODAY.isoformat(), "never 2022"
    assert telegram.texts_to(GROUP_CHAT_ID) == []


async def test_the_misread_date_is_dropped_and_noted_when_nothing_pairs(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(bill()))

    await sends(pipeline, bill(document_date="2022-11-06", amount=77_000.0), 226)

    [row] = rows(settings)
    assert row["expense_date"] == TODAY.isoformat()
    assert "2022-11-06 ignored as a misreading" in row["comment"]


def test_a_date_far_in_either_direction_is_dropped_and_a_hand_typed_one_still_wins():
    recipients = RecipientBook()

    def built(printed, stated_on=None):
        return build_expense(
            make_expense(document_date=printed),
            DocumentType.BILL,
            recipients,
            message_url=None,
            received_on=TODAY,
            stated_on=stated_on,
        )

    assert built("2022-11-06").expense_date == TODAY
    assert built((TODAY + timedelta(days=90)).isoformat()).expense_date == TODAY
    assert built((TODAY - timedelta(days=59)).isoformat()).expense_date == TODAY - timedelta(
        days=59
    ), "a date inside the reach is kept"
    typed = date(TODAY.year, TODAY.month, 1)
    assert built("2022-11-06", stated_on=typed).expense_date == typed


# --- recency, in both orders --------------------------------------------- #


async def test_transfer_then_bill_the_caption_names_the_payee_despite_distant_dates(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(pipeline, bill(document_date=days_ago(20)), 226, caption=NOTA)

    assert outcome.action is Action.ENRICHED_EXPENSE
    assert len(rows(settings)) == 1


async def test_bill_then_transfer_the_caption_names_the_vendor_despite_distant_dates(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(bill()))
    await sends(pipeline, bill(document_date=days_ago(20)), 224)

    outcome = await sends(pipeline, transfer(), 226, caption="Transfer for UD. CIPTA KARYA")

    assert outcome.action is Action.ENRICHED_EXPENSE
    assert len(rows(settings)) == 1


async def test_an_uncertain_recent_pair_is_asked_about_not_filed_twice(telegram, settings, stores):
    """Same amount and category, adjacent messages, but nothing names a link."""
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(pipeline, bill(document_date=days_ago(20)), 240)

    assert outcome.action is Action.ASKED_HUMAN
    assert len(rows(settings)) == 1, "no second row"
    [asked] = telegram.texts_to(GROUP_CHAT_ID)
    assert "for exactly this amount and still has no bill" in asked
    assert "needs a person" in asked


async def test_the_recency_question_names_what_it_matched_and_yes_merges(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)
    await sends(pipeline, bill(document_date=days_ago(20)), 240)
    [asked] = telegram.texts_to(GROUP_CHAT_ID)
    [row] = rows(settings)
    assert row["expense_id"] in asked and "message(s) before this one" in asked

    await send(pipeline, message_id=228, reply_to=telegram.last_question_id, text="ok")

    [merged] = rows(settings)
    assert merged["bill_sent"] and merged["transfer_sent"]


async def test_a_similar_pair_outside_the_recent_messages_gets_no_recency_pairing(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(pipeline, bill(document_date=days_ago(45)), 400, caption=NOTA)

    assert outcome.action is Action.CREATED_EXPENSE
    assert len(rows(settings)) == 2


async def test_same_amount_different_category_and_vendor_stays_separate(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)
    milk = bill(
        recipient="PT Susu Segar",
        category_1=Category1.OPERATIONS,
        category_2=Category2.SUPPLIES,
        description="Fresh milk",
        document_date=days_ago(40),
    )

    outcome = await sends(pipeline, milk, 240)

    assert outcome.action is Action.CREATED_EXPENSE
    assert len(rows(settings)) == 2
    assert telegram.texts_to(GROUP_CHAT_ID) == []


# --- adjacency: forwarded one right after the other ----------------------- #


async def test_the_photo_sent_just_before_is_the_pair_with_nothing_else_in_common(
    telegram, settings, stores
):
    """The real 533,775 and 830,000 pairs: no shared name, a bill with no day,
    captions that name nothing. They were asked about; adjacency pairs them."""
    pipeline = build(telegram, settings, stores, FakeClassifier(bill()))
    undated = bill(
        amount=533_775.0,
        recipient=None,
        document_date=None,
        category_2=Category2.SUPPLIES,
        category_1=Category1.OPERATIONS,
        description="kitchen ingredients",
    )
    await sends(pipeline, undated, 59, caption="Kitchen ingredients")

    outcome = await sends(
        pipeline,
        transfer(
            amount=533_775.0,
            recipient="RECIPIENT THREE AAAAA",
            document_date=days_ago(8),
            category_1=Category1.OPERATIONS,
            category_2=Category2.PROPERTY_MANAGEMENT,
            description="errand",
        ),
        60,
        caption="Reim",
    )

    assert outcome.action is Action.ENRICHED_EXPENSE
    [row] = rows(settings)
    assert row["bill_sent"] and row["transfer_sent"]
    assert telegram.texts_to(GROUP_CHAT_ID) == []


async def test_a_bot_reply_or_chatter_between_the_two_does_not_break_adjacency(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(
        pipeline,
        bill(
            recipient="Someone else",
            category_1=Category1.OPERATIONS,
            category_2=Category2.SUPPLIES,
        ),
        229,
    )

    assert outcome.action is Action.ENRICHED_EXPENSE
    assert len(rows(settings)) == 1


async def test_two_waiting_candidates_just_before_is_a_question_not_a_guess(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(transfer_txn_id="A"), 224)
    await sends(pipeline, transfer(transfer_txn_id="B", recipient="KADEK MOCK"), 225)

    outcome = await sends(pipeline, bill(), 226)

    assert outcome.action is Action.ASKED_HUMAN
    assert len(rows(settings)) == 2


async def test_adjacent_but_a_month_apart_is_still_a_question(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    outcome = await sends(pipeline, bill(document_date=days_ago(45)), 225)

    assert outcome.action is Action.ASKED_HUMAN


# --- a transfer for several bills, in both orders ------------------------ #

BILLS_K = (100, 200, 150)


async def test_bulk_bills_then_transfer_with_dates_that_disagree(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(bill()))
    for n, amount_k in enumerate(BILLS_K):
        await sends(
            pipeline,
            bill(amount=amount_k * 1000.0, document_date=days_ago(20), recipient=f"Toko {n}"),
            300 + n,
        )

    outcome = await sends(pipeline, transfer(amount=450_000.0, transfer_txn_id="TRX-B"), 303)

    assert outcome.action is Action.SETTLED_MANY
    filed = rows(settings)
    assert len(filed) == 3, "no fourth row for the transfer"
    assert all(row["transfer_sent"] for row in filed)


async def test_bulk_transfer_then_bills_with_dates_that_disagree(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer(amount=450_000.0)))
    await sends(pipeline, transfer(amount=450_000.0, transfer_txn_id="TRX-B"), 300)

    for n, amount_k in enumerate(BILLS_K):
        await sends(
            pipeline,
            bill(amount=amount_k * 1000.0, document_date=days_ago(20), recipient=f"Toko {n}"),
            301 + n,
        )

    filed = rows(settings)
    assert len(filed) == 3, "the transfer's own row was replaced by its bills"
    assert all(row["transfer_sent"] for row in filed)


# --- loose follow-up text ------------------------------------------------ #


async def test_loose_text_after_a_filed_receipt_is_answered_not_dropped(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)
    before = rows(settings)

    outcome = await send(pipeline, message_id=227, text="123k")

    assert outcome.action is Action.IGNORED
    [said] = telegram.texts_to(GROUP_CHAT_ID)
    assert "Reply directly to the photo" in said
    assert rows(settings) == before, "nothing was changed on a guess"


async def test_ordinary_chat_after_a_receipt_is_left_alone(telegram, settings, stores):
    pipeline = build(telegram, settings, stores, FakeClassifier(transfer()))
    await sends(pipeline, transfer(), 224)

    await send(pipeline, message_id=227, text="ok see you at the villa tomorrow morning")

    assert telegram.texts_to(GROUP_CHAT_ID) == []
