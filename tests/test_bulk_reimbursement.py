"""A transfer that pays existing unpaid bills settles them.

The real case from the staging group: five bills filed one by one (982 k once
each was rounded up), then one transfer of 979,712 IDR whose caption mentioned
both equipment and ingredients. The classifier flagged it as covering several
kinds of expense, the bot asked about it, and the answer listing the five bill
amounts was refused as a split that did not add up to the receipt.
"""

import pytest

from hari_lari_expense_tracking.brief import Part
from hari_lari_expense_tracking.expenses import Share, divide
from hari_lari_expense_tracking.schema import Action, DocumentType

from .conftest import GROUP_CHAT_ID, FakeClassifier, make_expense, make_result
from .test_matching import record
from .test_splitting import build, part, rows, send, splits_into

BILLS = [
    ("Restoware", 260),
    ("Toko 39", 99),
    ("Dapur Prima", 136),
    ("Bintang Supermarket Ubud", 107),
    ("Bintang Supermarket Ubud", 380),
]
CAPTION = "Bulk Reim kitchen equipments and ingredients, last 5 expenses sent"


def the_transfer(confidence: float = 0.95):
    return make_result(
        confidence=confidence,
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=979_712.0,
            recipient="PUTRA NOMINAL",
            transfer_txn_id="TRX-BULK-194",
            description="Bulk reimbursement of kitchen equipment and ingredients",
        ),
        covers_several=True,
    )


async def file_the_bills(stores) -> None:
    for n, (vendor, amount_k) in enumerate(BILLS, start=1):
        await stores[1].append_expense(
            record(f"exp_20261104_bill{n}", amount_k_idr=amount_k, vendor=vendor, bill_sent=True)
        )


def unpaid(settings) -> list[dict]:
    return [row for row in rows(settings) if not row["transfer_sent"]]


async def test_the_transfer_settles_the_five_bills_despite_covers_several(
    telegram, settings, stores
):
    await file_the_bills(stores)
    pipeline = build(telegram, settings, stores, FakeClassifier(the_transfer()))

    outcome = await send(pipeline, message_id=194, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.SETTLED_MANY
    assert telegram.texts_to(GROUP_CHAT_ID) == [], "no question was asked"
    filed = rows(settings)
    assert len(filed) == 5, "no sixth row for the transfer"
    assert unpaid(settings) == []
    assert all(row["transfer_txn_id"] == "TRX-BULK-194" for row in filed)


async def test_a_payment_that_would_be_new_is_filed_and_the_flag_only_recorded(
    telegram, settings, stores
):
    """Nothing here for it to settle, and the flag no longer holds it back.

    Reconcile divides a payment like this only as its caption divides it, and
    this caption gives no shares.
    """
    pipeline = build(telegram, settings, stores, FakeClassifier(the_transfer()))

    outcome = await send(pipeline, message_id=194, with_photo=True, caption=CAPTION)

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == []
    assert len(rows(settings)) == 1


async def test_listing_the_bill_amounts_in_answer_settles_rather_than_splits(
    telegram, settings, stores
):
    """The question was already open when the bills arrived, as in staging."""
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(the_transfer(confidence=0.5)),
        splits_into(*(part(amount_k * 1000, vendor) for vendor, amount_k in BILLS)),
    )
    await send(pipeline, message_id=194, with_photo=True, caption=CAPTION)
    await file_the_bills(stores)
    telegram.sent.clear()

    outcome = await send(
        pipeline,
        message_id=196,
        reply_to=telegram.last_question_id,
        text="260k Restoware, 99k toko 39, 136k dapur Prima, 107k Bintang, 380k Bintang",
    )

    assert outcome.action is Action.SETTLED_MANY
    assert unpaid(settings) == []
    assert len(rows(settings)) == 5
    assert not any("come to" in text for text in telegram.texts_to(GROUP_CHAT_ID))


async def test_a_genuine_split_is_still_divided_not_settled(telegram, settings, stores):
    """Amounts that match no unpaid bill are a division, as before."""
    await stores[1].append_expense(record("exp_20261104_other", amount_k_idr=50, bill_sent=True))
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(the_transfer(confidence=0.5)),
        splits_into(part(900_000, "equipment"), part(79_712, "ingredients")),
    )
    await send(pipeline, message_id=194, with_photo=True, caption=CAPTION)
    pipeline._classify = FakeClassifier(the_transfer(confidence=0.5))

    outcome = await send(
        pipeline,
        message_id=196,
        reply_to=telegram.last_question_id,
        text="900k equipment, 79,712 ingredients",
    )

    assert outcome.action is not Action.SETTLED_MANY
    assert len([row for row in rows(settings) if row["bill_sent"]]) == 1


# --- dividing with rounded-up figures ------------------------------------ #


def test_parts_rounded_up_to_the_thousand_are_accepted():
    parts = [Part(amount_idr=k * 1000, what=vendor) for vendor, k in BILLS]

    shares, complaint = divide(979_712, parts)

    assert complaint == ""
    assert sum(share.amount_idr for share in shares) == 979_712, "rows add up to the receipt"
    assert shares[4] == Share(377_712, BILLS[4][0]), "the largest part absorbs the 2,288"


def test_a_gap_beyond_rounding_is_refused_and_says_so():
    shares, complaint = divide(979_712, [part(600_000, "equipment"), part(390_000, "ingredients")])

    assert shares == []
    assert "over by 10.288 IDR" in complaint
    assert "more than that" in complaint


@pytest.mark.parametrize("gap", [-2_000, 2_000])
def test_two_parts_may_each_be_a_thousand_out(gap):
    shares, complaint = divide(1_000_000, [part(500_000, "a"), part(500_000 + gap, "b")])

    assert complaint == ""
    assert sum(share.amount_idr for share in shares) == 1_000_000
