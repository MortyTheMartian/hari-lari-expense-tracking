"""Answering a question by replying to it in the group.

The questions are asked under the receipt, so an answer is a reply in the same
thread. Anyone in the group may give one, because whoever bought the thing
knows what it cost, and waiting for the owner is what leaves a batch open.

The case worth protecting is the batch: five bills and one transfer, with one
bill too creased to read. The transfer is held back until that bill is
settled, and the total typed in reply has to close the whole batch rather than
just the bill it was about.
"""

import json

import pytest

from hari_lari_expense_tracking import matching
from hari_lari_expense_tracking.brief import Intent
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import (
    DATE_GIVEN_BY_HAND,
    Action,
    Category1,
    Category2,
    DocumentType,
    MessageKind,
)
from hari_lari_expense_tracking.telegram import Update

from .conftest import (
    GROUP_CHAT_ID,
    OWNER_CHAT_ID,
    FakeClassifier,
    FakeUnderstander,
    days_ago,
    make_brief,
    make_expense,
    make_result,
)

# Before `_no_adjacency` switches it off for every test here.
SENT_TOGETHER = matching.ADJACENT_MESSAGES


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


async def send(pipeline, **kwargs):
    from .conftest import make_update

    return await pipeline.handle(Update.model_validate(make_update(**kwargs)))


def rows(settings) -> list[dict]:
    path = settings.data_dir / "expenses.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


async def ask_about_an_unreadable_bill(
    telegram, settings, stores, sent_days_ago: int = 0, caption: str | None = None
):
    """A bill whose total nobody could read, so it becomes a question."""
    unreadable = make_result(
        kind=MessageKind.INCONCLUSIVE,
        document_type=DocumentType.BILL,
        note="A seller's invoice marked Lunas; the total is faint.",
        expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
        confidence=0.4,
    )
    pipeline = build(telegram, settings, stores, FakeClassifier(unreadable))
    outcome = await send(
        pipeline, message_id=7, with_photo=True, sent_days_ago=sent_days_ago, caption=caption
    )
    assert outcome.action is Action.ASKED_HUMAN
    return pipeline


async def test_a_total_typed_in_reply_files_the_row(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    outcome = await send(pipeline, message_id=8, text="260000", reply_to=telegram.last_question_id)

    assert outcome.action is Action.CREATED_EXPENSE
    assert [row["amount_k_idr"] for row in rows(settings)] == [260]


async def test_the_row_belongs_to_the_receipt_not_to_the_reply(telegram, settings, stores):
    """The photo is the evidence, so the link has to point at the photo."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    await send(pipeline, message_id=8, text="260k", reply_to=telegram.last_question_id)

    [row] = rows(settings)
    assert row["bill_photo_url"].endswith("/7"), "the receipt, not the message answering it"


async def test_a_bill_answered_days_later_keeps_the_day_it_arrived(telegram, settings, stores):
    """The photo is Tuesday's and the answer is Friday's.

    A bill with no transfer is dated by the day it reached the group, and the
    row belongs to the photo rather than to the sentence about it. Dating it
    by the answer moved every corrected bill forward to whenever someone got
    round to replying, which is days away from the transfer reimbursing it and
    outside the window that pairs the two.
    """
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores, sent_days_ago=3)

    await send(pipeline, message_id=8, text="260000", reply_to=telegram.last_question_id)

    [row] = rows(settings)
    assert row["expense_date"] == days_ago(3), "the day of the photo, not of the answer"


async def test_a_date_typed_beside_the_photo_outlives_the_question(telegram, settings, stores):
    """The caption belongs to the photo, so it still dates the row once answered."""
    pipeline = await ask_about_an_unreadable_bill(
        telegram, settings, stores, sent_days_ago=1, caption=f"nota {days_ago(5)}"
    )

    await send(pipeline, message_id=8, text="260000", reply_to=telegram.last_question_id)

    [row] = rows(settings)
    assert row["expense_date"] == days_ago(5)
    assert DATE_GIVEN_BY_HAND in row["comment"]


async def test_an_answer_is_confirmed_in_the_group(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    await send(pipeline, message_id=8, text="260000", reply_to=telegram.last_question_id)

    assert any("Done:" in text for text in telegram.texts_to(GROUP_CHAT_ID))


async def test_the_owner_is_told_what_was_answered_and_by_whom(telegram, settings, stores):
    """Anyone may answer, so the owner asked to be told when someone does."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    await send(pipeline, message_id=8, text="260000", reply_to=telegram.last_question_id)

    [notice] = telegram.texts_to(OWNER_CHAT_ID)
    assert "@ray" in notice, "who answered"
    assert "260000" in notice, "what they said"
    assert "the total is faint" in notice.lower(), "which photo it was about"


async def test_an_unusable_answer_is_queried_rather_than_guessed(telegram, settings, stores):
    """ "260" could be 260 rupiah or 260 thousand, so it is sent back as the follow-up."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    outcome = await send(pipeline, message_id=8, text="260", reply_to=telegram.last_question_id)

    assert outcome.action is Action.ASKED_HUMAN
    assert await stores[0].times_asked(GROUP_CHAT_ID, 7) == 2
    assert rows(settings) == []
    assert any("260000 or 260k" in text for text in telegram.texts_to(GROUP_CHAT_ID))


async def test_a_refusal_keeps_it_out_of_the_books(telegram, settings, stores):
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)

    outcome = await send(pipeline, message_id=8, text="no", reply_to=telegram.last_question_id)

    assert outcome.action is Action.IGNORED
    assert rows(settings) == []


async def test_ok_accepts_the_reading_without_asking_matching_again(telegram, settings, stores):
    """A person has looked at it, so the same doubt is not raised twice."""
    doubtful = make_result(confidence=0.4, note="A legible bill I was unsure about.")
    pipeline = build(telegram, settings, stores, FakeClassifier(doubtful))
    await send(pipeline, message_id=7, with_photo=True)

    outcome = await send(pipeline, message_id=8, text="ok", reply_to=telegram.last_question_id)

    assert outcome.action is Action.CREATED_EXPENSE
    assert len(rows(settings)) == 1


async def the_batch_of_five(telegram, settings, stores):
    """The night of 4 November 2026, up to the point a person is needed.

    Four legible bills, one creased invoice nobody could read, and a transfer
    of 979,712 reimbursing all five. The transfer is held, not filed, because
    the bills it can see only come to 722 k and the creased one is still being
    asked about. Returns the pipeline, the id of the question about the bill,
    and the id of the transfer, since a reply under either is a place to answer.
    """
    legible = [(136_000, "DAPUR PRIMA"), (99_000, "TOKO 39"), (107_000, "BINTANG")]
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    for index, (amount, vendor) in enumerate(legible, start=1):
        pipeline._classify = FakeClassifier(
            make_result(
                document_type=DocumentType.BILL,
                expense=make_expense(amount=amount, recipient=vendor, transfer_txn_id=None),
            )
        )
        await send(pipeline, message_id=index, with_photo=True)
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(amount=379_279, recipient="BINTANG UBUD", transfer_txn_id=None),
        )
    )
    await send(pipeline, message_id=4, with_photo=True)
    assert len(rows(settings)) == 4, "the four legible bills"

    # The creased one: a reading too poor to file.
    pipeline._classify = FakeClassifier(
        make_result(
            kind=MessageKind.INCONCLUSIVE,
            document_type=DocumentType.BILL,
            note="A seller's invoice marked Lunas; the total is faint.",
            expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
            confidence=0.4,
        )
    )
    await send(pipeline, message_id=5, with_photo=True)
    bill_question = telegram.last_question_id

    # The transfer, which overshoots every bill on file.
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.TRANSFER_RECEIPT,
            expense=make_expense(
                amount=979_712, recipient="PUTRA NOMINAL", transfer_txn_id="TRF-170182"
            ),
        )
    )
    transfer = await send(pipeline, message_id=6, with_photo=True)
    assert transfer.action is Action.HELD, "held back rather than double counted"
    assert telegram.last_question_id == bill_question, "and nothing was asked about it"
    assert len(rows(settings)) == 4, "no fifth row for the transfer"
    return pipeline, bill_question, 6


def closed_cleanly(settings) -> list[dict]:
    """The batch as it should end: five bills totalling 982 k, all settled."""
    filed = rows(settings)
    assert len(filed) == 5, "five bills, and the transfer still not a row of its own"
    assert sum(row["amount_k_idr"] for row in filed) == 982
    assert all(row["transfer_sent"] for row in filed), "the transfer settled every one of them"
    assert not any(row["vendor"] == "PUTRA NOMINAL" for row in filed), "nobody paid the payer"
    return filed


async def test_one_total_closes_the_whole_batch(telegram, settings, stores):
    """Typing the missing total files that bill and lets the transfer settle
    all five, so the month carries 982 k of bills rather than those plus the
    transfer again."""
    pipeline, bill_question, _ = await the_batch_of_five(telegram, settings, stores)

    outcome = await send(pipeline, message_id=7, text="260000", reply_to=bill_question)

    assert outcome.action is Action.CREATED_EXPENSE
    closed_cleanly(settings)


async def test_a_total_typed_under_the_transfer_still_corrects_the_bill(telegram, settings, stores):
    """What went wrong on 5 November 2026.

    The question is asked under the transfer, so that is where the answer gets
    typed, and the bot applied it to the transfer itself: a 979,712 transfer
    filed as a 260 k expense to the person it was reimbursing. A figure always
    describes a bill, because a transfer's total is machine-printed on a bank
    screenshot and is never the thing in doubt.
    """
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)

    outcome = await send(pipeline, message_id=7, text="260000", reply_to=under_the_transfer)

    assert outcome.action is Action.CREATED_EXPENSE
    closed_cleanly(settings)


async def test_a_sentence_reclassifies_the_whole_expense(telegram, settings, stores, monkeypatch):
    """The reply that was discarded, verbatim, from the group.

    It names the shop and what was bought as well as the total, and the
    reading that prompted the question had all three wrong, so the photo goes
    back to the model with the sentence beside it rather than the figure being
    patched into a row that still says Unknown.

    Recategorised, the knife shares nothing with the transfer, so the batch is
    settled because the five were sent just before it, as they were that night.
    """
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)
    monkeypatch.setattr(matching, "ADJACENT_MESSAGES", SENT_TOGETHER)
    pipeline._classify = reread = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            confidence=0.95,
            note="Re-read with the group's answer: a Restoware till receipt.",
            expense=make_expense(
                amount=260_000,
                recipient="Restoware",
                description="kitchen knife",
                category_1=Category1.OPERATIONS,
                category_2=Category2.TOOLS_EQUIPMENT,
                transfer_txn_id=None,
            ),
        )
    )

    await send(
        pipeline,
        message_id=7,
        text=(
            "The Lunas/Restoware expense is 260k IDR for a kitchen knife. "
            "The total of the five bills are reimbursed by the single transfer."
        ),
        reply_to=under_the_transfer,
    )

    image, caption = reread.calls[-1]
    assert image, "the photo went back with the answer, not the answer alone"
    assert "kitchen knife" in caption, "and the answer went with the photo"

    corrected = next(row for row in closed_cleanly(settings) if row["amount_k_idr"] == 260)
    assert corrected["vendor"] == "Restoware", "not the Unknown it was read as"
    assert corrected["description"] == "kitchen knife"
    assert corrected["category_2"] == Category2.TOOLS_EQUIPMENT.value, "recategorised too"
    assert "kitchen knife" in corrected["comment"], "the correction shows in the sheet"


@pytest.fixture(autouse=True)
def _no_adjacency(monkeypatch):
    """These tests are about answering a question, so they need one to be asked.

    Message ids 1 and 2 are adjacent, which pairs them outright. Adjacency has
    its own tests in test_recent_reconciliation.
    """
    monkeypatch.setattr(matching, "ADJACENT_MESSAGES", -1)


async def asked_whether_two_are_one(telegram, settings, stores, understander=None):
    """A till receipt and the transfer paying it back, a week apart.

    The amounts agree to the rupiah, so the bot asks instead of guessing. This
    is the real 533,775 pair that was filed as two rows for the same money.
    """
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()), understander)
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(
                amount=533_775, recipient="Unknown", document_date=None, transfer_txn_id=None
            ),
        )
    )
    await send(pipeline, message_id=1, with_photo=True)
    assert len(rows(settings)) == 1, "the bill, filed under the day it arrived"

    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.TRANSFER_RECEIPT,
            expense=make_expense(
                amount=533_775, recipient="RECIPIENT THREE AAAAA", document_date=days_ago(7)
            ),
        )
    )
    asked = await send(pipeline, message_id=2, with_photo=True)
    assert asked.action is Action.ASKED_HUMAN, "not quietly filed a second time"
    return pipeline


def merged_into_one(settings) -> dict:
    [one] = rows(settings)
    assert one["amount_k_idr"] == 534, "one expense, not two"
    assert one["bill_photo_url"] and one["transfer_photo_url"], "with both halves on it"
    return one


async def test_ok_to_a_merge_question_merges_rather_than_filing_a_row(telegram, settings, stores):
    """ "ok" has to mean the merge that was proposed.

    Creating a row instead is the very double count the question was raised to
    prevent.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)

    outcome = await send(pipeline, message_id=3, text="ok", reply_to=telegram.last_question_id)

    assert outcome.action is Action.ENRICHED_EXPENSE
    merged_into_one(settings)


async def test_a_sentence_about_two_rows_merges_without_re_reading_the_photo(
    telegram, settings, stores
):
    """ "They belong to the same expense." was typed and nothing was filed.

    It read as a correction because it was prose, so the photograph went back
    to the model, which of course still could not tell which rows go together,
    and the same question was asked a second time. No amount of re-reading a
    bank screenshot answers a question about which rows belong to each other.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)
    read_before = len(pipeline._classify.calls)
    asked_before = len(telegram.texts_to(GROUP_CHAT_ID))

    outcome = await send(
        pipeline,
        message_id=3,
        text="They belong to the same expense.",
        reply_to=telegram.last_question_id,
    )

    assert outcome.action is Action.ENRICHED_EXPENSE
    merged_into_one(settings)
    assert len(pipeline._classify.calls) == read_before, "the photo was not read again"
    said = telegram.texts_to(GROUP_CHAT_ID)[asked_before:]
    assert not any("needs a person" in text for text in said), "and was not asked again"


async def test_a_reply_to_a_superseded_question_still_finds_its_receipt(telegram, settings, stores):
    """An unusable answer gets the question put again, as a new message.

    The person is still looking at the first bubble and replies to that one,
    while a second question is open about something else. Matching the reply
    against the questions currently open misses it, because the log keeps only
    the newest word on each receipt and that word names the new bubble. With
    one question waiting it would land anyway; with two, the one thing that
    says where it belongs is the id of the bubble it replied to.
    """
    corrects = make_brief(
        intent=Intent.CORRECTS_THE_READING,
        about=2,
        note="A correction to what the photo says.",
    )
    gives_up = make_brief(intent=Intent.UNCLEAR, confidence=0.2)
    pipeline = await asked_whether_two_are_one(
        telegram, settings, stores, FakeUnderstander(readings=[corrects, gives_up])
    )
    first_bubble = telegram.last_question_id

    pipeline._classify = FakeClassifier(
        make_result(
            kind=MessageKind.INCONCLUSIVE,
            document_type=DocumentType.BILL,
            note="A seller's invoice marked Lunas; the total is faint.",
            expense=make_expense(amount=0.0, recipient="UNKNOWN", transfer_txn_id=None),
            confidence=0.4,
        )
    )
    second = await send(pipeline, message_id=3, with_photo=True)
    assert second.action is Action.ASKED_HUMAN, "two questions are now waiting"

    # A correction the re-reading rejects, which puts the first question again
    # under a new bubble while the person is still looking at the old one.
    pipeline._classify = FakeClassifier(
        make_result(
            kind=MessageKind.INCONCLUSIVE, expense=None, note="That does not fit the photo."
        )
    )
    await send(pipeline, message_id=4, text="that one was the knife", reply_to=first_bubble)
    assert telegram.last_question_id != first_bubble, "the first question was put again"

    outcome = await send(pipeline, message_id=5, text="ok", reply_to=first_bubble)

    assert outcome.action is Action.ENRICHED_EXPENSE, "the old bubble still points at its receipt"
    assert any(row["amount_k_idr"] == 534 for row in rows(settings)), "the pair it was about"


async def test_an_answer_to_a_settled_question_is_told_what_happened(telegram, settings, stores):
    """Two people reach for the same question, or a batch closes mid-typing.

    Acting on the second answer would file against a receipt that is already
    accounted for, and dropping it silently looks exactly like acting on it.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)
    bubble = telegram.last_question_id
    await send(pipeline, message_id=3, text="ok", reply_to=bubble)
    merged_into_one(settings)

    outcome = await send(pipeline, message_id=4, text="yes same expense", reply_to=bubble)

    assert outcome.action is Action.IGNORED
    merged_into_one(settings), "and nothing was filed a second time"
    assert "already filed as" in telegram.texts_to(GROUP_CHAT_ID)[-1], "and as what"


async def test_which_answer_settled_which_question_is_on_the_record(telegram, settings, stores):
    """Readable back as a field, not parsed out of a sentence.

    With several questions open at once, the audit trail from a row to the
    answer that decided it is the only way to check the right one was used.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)
    bubble = telegram.last_question_id

    await send(pipeline, message_id=3, text="ok", reply_to=bubble)

    messages, _ = stores
    answered = [record for record in messages._records() if record.action is Action.ANSWERED]
    [record] = answered
    assert record.message_id == 3, "the answer's own id"
    assert record.question_message_id == bubble, "and the question it answered"


async def test_a_captioned_photo_is_a_document_even_while_a_question_is_open(
    telegram, settings, stores
):
    """The gardening invoice, captioned "Gardening", sent while a question was
    open about the kitchen batch.

    The caption was read as an answer to that question, the model could not
    make it one, and the photo was never downloaded or filed: has_photo true,
    photo_path null, nothing in the books. A batch is photographed one piece
    at a time, so a question is open for most of it, and nothing about
    captioning a photo says it is answering anything.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(
                amount=830_000, recipient="KETUT SAMPLER", document_date=None, transfer_txn_id=None
            ),
        )
    )

    outcome = await send(pipeline, message_id=3, text="Gardening", with_photo=True)

    assert outcome.action is Action.CREATED_EXPENSE, "read as the document it is"
    assert any(row["amount_k_idr"] == 830 for row in rows(settings)), "the gardening bill is filed"
    assert list(settings.photo_dir.glob("*.jpg")), "and its photo was kept"


async def test_an_answer_with_nothing_waiting_is_told_so_rather_than_dropped(
    telegram, settings, stores
):
    """The real one: "The gardening invoice and the transfer belong to the
    same expense." was typed when the bot had no record of either photo.

    It was logged as ignored and nothing was said, so it looked for all the
    world like it had been acted on. Silence is the one answer the bot must
    not give here, because there is no way to tell it from agreement.
    """
    pipeline = build(
        telegram,
        settings,
        stores,
        FakeClassifier(make_result()),
        FakeUnderstander(make_brief(intent=Intent.UNCLEAR, confidence=0.3)),
    )

    outcome = await send(
        pipeline,
        message_id=1,
        text='The gardening invoice and the transfer "gardening" belong to the same expense.',
    )

    assert outcome.action is Action.IGNORED, "there is nothing it could be filed against"
    [said] = telegram.texts_to(GROUP_CHAT_ID)
    assert "no question open" in said and "send the photo again" in said


async def test_the_group_talking_among_itself_is_left_alone(telegram, settings, stores):
    """The price of speaking up when nothing is waiting.

    Every message in the group reaches this path, and most of them are people
    talking to each other. Replying to all of it would be worse than the
    silence being fixed.
    """
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    outcome = await send(pipeline, message_id=1, text="the delivery is here, who is signing?")

    assert outcome.action is Action.IGNORED
    assert telegram.texts_to(GROUP_CHAT_ID) == [], "and said nothing"


async def test_the_cost_of_reading_an_answer_is_recorded(telegram, settings, stores):
    """Cost per expense is the number this was built to keep under $0.02.

    An answer read by the model is spend like any other, and charging it to
    the message that was answered is what keeps it visible.
    """
    pipeline = await asked_whether_two_are_one(telegram, settings, stores)

    await send(pipeline, message_id=3, text="They belong to the same expense.")

    logged = [
        json.loads(line)
        for line in (settings.data_dir / "log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    answered = [entry for entry in logged if entry["action"] == Action.ANSWERED.value]
    assert answered, "the answer was recorded"
    assert all(entry["cost_usd"] > 0 for entry in answered), "with what reading it cost"


@pytest.mark.parametrize("answer", ["Same expense", "Ok", "sama"])
async def test_an_answer_typed_plainly_in_the_group_still_lands(telegram, settings, stores, answer):
    """Replying to the bubble is a gesture people forget on a phone.

    "Same expense" and "Ok" were both typed straight into the group and both
    ignored, leaving the double count standing. With one question waiting
    there is nothing else they could be about.
    """
    pipeline = await asked_whether_two_are_one(
        telegram,
        settings,
        stores,
        FakeUnderstander(
            make_brief(intent=Intent.AGREES, about=2, note="They are two halves of one expense.")
        ),
    )

    outcome = await send(pipeline, message_id=3, text=answer)

    assert outcome.action is Action.ENRICHED_EXPENSE
    merged_into_one(settings)


async def test_plain_text_after_more_photos_is_not_taken_for_the_older_question(
    telegram, settings, stores
):
    """Messages 143 to 151 of the backfill, replayed without the questions in between.

    "This is a separate expense" was about the photo just sent, but the only
    open question was about a 1,086 k transfer four photos earlier, and taking
    it for that filed the transfer as a row of its own.
    """
    pipeline = await asked_whether_two_are_one(
        telegram,
        settings,
        stores,
        FakeUnderstander(make_brief(intent=Intent.ITS_OWN_EXPENSE, about=2)),
    )
    for message_id, amount in zip(range(10, 14), (61_000, 72_000, 83_000, 94_000), strict=True):
        pipeline._classify = FakeClassifier(
            make_result(
                document_type=DocumentType.BILL,
                expense=make_expense(
                    amount=amount, recipient=f"Shop {amount}", transfer_txn_id=None
                ),
            )
        )
        await send(pipeline, message_id=message_id, with_photo=True)

    outcome = await send(pipeline, message_id=14, text="This is a separate expense")

    assert outcome.action is Action.IGNORED
    assert len(rows(settings)) == 5, "the transfer was not filed on its own"
    assert "asked a while ago" in telegram.texts_to(GROUP_CHAT_ID)[-1]


async def test_a_sentence_after_a_cold_start_still_reads_the_photo(telegram, settings, stores):
    """The case file_id exists for: nothing on disk, so the photo is fetched again.

    Without it the correction fell back to the typed figure and left the row
    saying Unknown.
    """
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)
    for photo in settings.photo_dir.glob("*.jpg"):
        photo.unlink()
    telegram.downloaded.clear()
    pipeline._classify = reread = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            confidence=0.95,
            expense=make_expense(
                amount=260_000,
                recipient="Restoware",
                description="kitchen knife",
                transfer_txn_id=None,
            ),
        )
    )

    await send(
        pipeline,
        message_id=7,
        text="The Restoware bill is 260k for a kitchen knife",
        reply_to=under_the_transfer,
    )

    assert telegram.downloaded == ["large"], "fetched from Telegram by its file_id"
    [(image, _)] = reread.calls
    assert image == telegram.photo_bytes
    corrected = next(row for row in closed_cleanly(settings) if row["amount_k_idr"] == 260)
    assert corrected["vendor"] == "Restoware", "read again, not left as Unknown"


async def test_the_photo_on_disk_stands_in_when_telegram_cannot_be_reached(
    telegram, settings, stores
):
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)

    async def unreachable(file_id: str) -> bytes:
        raise RuntimeError("telegram is down")

    telegram.download_photo = unreachable
    pipeline._classify = reread = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            confidence=0.95,
            expense=make_expense(amount=260_000, recipient="Restoware", transfer_txn_id=None),
        )
    )

    await send(
        pipeline,
        message_id=7,
        text="The Restoware bill is 260k for a kitchen knife",
        reply_to=under_the_transfer,
    )

    [(image, _)] = reread.calls
    assert image == telegram.photo_bytes, "the local copy was used"


async def test_the_file_id_is_kept_with_the_receipt_through_an_answer(telegram, settings, stores):
    """An answer re-logs the receipt, and must not forget the photo's handle."""
    await ask_about_an_unreadable_bill(telegram, settings, stores)
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    await send(pipeline, message_id=8, text="260k", reply_to=telegram.last_question_id)

    records = [
        json.loads(line)
        for line in (settings.data_dir / "log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    receipt = [record for record in records if record["message_id"] == 7]
    assert receipt and all(record["file_id"] == "large" for record in receipt)


async def test_a_sentence_falls_back_to_its_figure_when_the_photo_is_gone(
    telegram, settings, stores
):
    """Losing the answer would be worse than filing a row short of detail."""
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)
    for photo in settings.photo_dir.glob("*.jpg"):
        photo.unlink()

    async def unreachable(file_id: str) -> bytes:
        raise RuntimeError("telegram is down")

    telegram.download_photo = unreachable

    await send(
        pipeline,
        message_id=7,
        text="The Restoware bill is 260k for a kitchen knife",
        reply_to=under_the_transfer,
    )

    closed_cleanly(settings)


async def test_the_model_objecting_asks_again_rather_than_filing(telegram, settings, stores):
    """A thousandfold slip is the one mistake worth stopping for.

    Only the photo can say whether what was typed fits it, so when the
    re-reading says it does not, the figure is not filed on its own.
    """
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)
    pipeline._classify = FakeClassifier(
        make_result(
            kind=MessageKind.INCONCLUSIVE,
            document_type=DocumentType.BILL,
            expense=None,
            note="The answer says 260k but the total reads 2,600,000.",
        )
    )

    outcome = await send(
        pipeline,
        message_id=7,
        text="The Restoware bill is 260k for a kitchen knife",
        reply_to=under_the_transfer,
    )

    assert outcome.action is Action.ASKED_HUMAN
    assert len(rows(settings)) == 4, "nothing filed on a figure the photo contradicts"
    assert any("2,600,000" in text for text in telegram.texts_to(GROUP_CHAT_ID))


async def test_the_cost_of_re_reading_is_recorded(telegram, settings, stores):
    """Corrections are cheap but not free, and the budget per expense is a cent."""
    pipeline, _, under_the_transfer = await the_batch_of_five(telegram, settings, stores)
    pipeline._classify = FakeClassifier(
        make_result(
            document_type=DocumentType.BILL,
            expense=make_expense(amount=260_000, recipient="Restoware", transfer_txn_id=None),
            cost_tokens=(2100, 700),
        )
    )

    await send(
        pipeline,
        message_id=7,
        text="The Restoware bill is 260k for a kitchen knife",
        reply_to=under_the_transfer,
    )

    logged = [
        json.loads(line)
        for line in (settings.data_dir / "log.jsonl").read_text().splitlines()
        if line.strip()
    ]
    assert any(entry["output_tokens"] == 700 for entry in logged), "the re-reading was paid for"


async def test_an_amount_typed_without_using_reply_still_answers(telegram, settings, stores):
    """Replying properly is a gesture people skip; typing the figure is not.

    Both of these went unanswered in the group, logged as "no photo and no
    /expense command", because neither used Telegram's reply gesture.
    """
    pipeline, _, _ = await the_batch_of_five(telegram, settings, stores)

    outcome = await send(pipeline, message_id=7, text="260k")

    assert outcome.action is Action.CREATED_EXPENSE
    closed_cleanly(settings)


async def test_the_answer_itself_is_written_to_the_log(telegram, settings, stores):
    """Entries were written against the photo, so nothing recorded what was
    typed, and a redelivered message would apply the same answer twice."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    await send(pipeline, message_id=8, text="260k")

    logged = [
        json.loads(line) for line in (settings.data_dir / "log.jsonl").read_text().splitlines()
    ]
    answers = [entry for entry in logged if entry["action"] == Action.ANSWERED.value]

    assert [entry["message_id"] for entry in answers] == [8]
    assert answers[0]["body"] == "260k"
    assert await pipeline._log.seen(answers[0]["chat_id"], 8), "so a retry is harmless"


async def test_chatter_is_not_treated_as_an_answer_while_a_question_is_open(
    telegram, settings, stores
):
    """The bot has to stay out of a conversation it was not part of."""
    pipeline = await ask_about_an_unreadable_bill(telegram, settings, stores)
    said_before = len(telegram.texts_to(GROUP_CHAT_ID))

    outcome = await send(pipeline, message_id=8, text="who paid for this one?")

    assert outcome.action is Action.IGNORED
    assert rows(settings) == []
    assert len(telegram.texts_to(GROUP_CHAT_ID)) == said_before, "and says nothing back"


async def test_a_reply_to_something_that_was_never_a_question_is_ignored(
    telegram, settings, stores
):
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    outcome = await send(pipeline, message_id=8, text="260000", reply_to=999)

    assert outcome.action is Action.IGNORED
    assert rows(settings) == []


async def test_ordinary_chatter_is_still_ignored(telegram, settings, stores):
    """A reply to a person, not to a question, is not an answer."""
    pipeline = build(telegram, settings, stores, FakeClassifier(make_result()))

    outcome = await send(pipeline, message_id=8, text="thanks!", reply_to=999)

    assert outcome.action is Action.IGNORED
