"""What the pipeline does once the classifier has given a verdict."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import Action, MessageKind
from hari_lari_expense_tracking.store import JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import GROUP_CHAT_ID, FakeClassifier, make_result, make_update


def build(telegram, settings, classifier):
    return ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
        classifier=classifier,
    )


def logged_everything(settings) -> list[dict]:
    text = settings.message_log_path.read_text(encoding="utf-8").strip()
    return [json.loads(line) for line in text.splitlines() if line]


def logged(settings) -> list[dict]:
    """What the group sent, without what the bot said back."""
    return [row for row in logged_everything(settings) if row["action"] != "bot_said"]


async def handle(pipeline, **kwargs):
    return await pipeline.handle(Update.model_validate(make_update(**kwargs)))


async def test_a_confident_expense_is_held_for_the_sheet(telegram, settings):
    classifier = FakeClassifier()
    pipeline = build(telegram, settings, classifier)

    outcome = await handle(pipeline, with_photo=True, caption="semen")

    assert outcome.action is Action.AWAITING_SHEET
    assert classifier.calls == [(telegram.photo_bytes, "semen")]


async def test_the_verdict_and_its_cost_are_written_to_the_log(telegram, settings):
    pipeline = build(telegram, settings, FakeClassifier())

    await handle(pipeline, with_photo=True)

    row = logged(settings)[0]
    assert row["kind"] == MessageKind.EXPENSE.value
    assert row["confidence"] == pytest.approx(0.95)
    assert row["model"] == "gpt-6-luna"
    assert row["input_tokens"] == 1700
    assert row["reasoning_tokens"] == 200
    assert row["cost_usd"] > 0
    assert row["classification"]["documents"][0]["amount"] == 102_500.0


async def test_a_photo_that_is_not_an_expense_is_recorded_and_dropped(telegram, settings):
    classifier = FakeClassifier(
        make_result(kind=MessageKind.NOT_EXPENSE, note="A photo of the building site.")
    )
    pipeline = build(telegram, settings, classifier)

    outcome = await handle(pipeline, with_photo=True)

    assert outcome.action is Action.IGNORED
    assert "building site" in outcome.detail
    assert logged(settings)[0]["kind"] == MessageKind.NOT_EXPENSE.value


async def test_an_inconclusive_verdict_asks_in_the_group_under_the_photo(telegram, settings):
    """The photos are in the group, so that is where a question can be looked at.

    A direct message would mean scrolling back to the group to see what was
    being asked about, and the answer is usually a figure only visible on the
    receipt itself.
    """
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="The total is cut off.", expense=None)
    )
    pipeline = build(telegram, settings, classifier)

    outcome = await handle(pipeline, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN
    assert len(telegram.sent) == 1
    chat_id, text = telegram.sent[0]
    assert chat_id == GROUP_CHAT_ID, "asked where the receipts are"
    assert telegram.replies_to == [100], "threaded under the photo it is about"
    assert "The total is cut off." in text


async def test_the_question_is_remembered_by_the_message_it_was_asked_as(telegram, settings):
    """Telegram gives only one level of reply, so the link has to be stored."""
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="unreadable", expense=None)
    )
    pipeline = build(telegram, settings, classifier)

    await handle(pipeline, with_photo=True)

    assert logged(settings)[0]["question_message_id"] == telegram.last_question_id


async def test_an_expense_below_the_confidence_threshold_asks_rather_than_writes(
    telegram, settings
):
    pipeline = build(telegram, settings, FakeClassifier(make_result(confidence=0.4)))

    outcome = await handle(pipeline, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN
    assert "0.40 is below 0.75" in outcome.detail


async def test_the_question_carries_the_figures_so_it_can_be_answered_from_the_phone(
    telegram, settings
):
    pipeline = build(telegram, settings, FakeClassifier(make_result(confidence=0.4)))

    await handle(pipeline, with_photo=True, caption="buat semen")

    _, text = telegram.sent[0]
    assert "102,500 IDR" in text
    assert "I Wayan Test" in text
    assert "Construction / Construction Materials" in text
    assert "buat semen" in text


async def test_raising_the_threshold_turns_a_written_expense_into_a_question(telegram, settings):
    settings.confidence_threshold = 0.99
    pipeline = build(telegram, settings, FakeClassifier(make_result(confidence=0.95)))

    outcome = await handle(pipeline, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN


async def test_a_failed_direct_message_still_records_the_decision_as_needed(telegram, settings):
    async def explode(chat_id, text, reply_to_message_id=None):
        raise RuntimeError("the owner has never started a chat with the bot")

    telegram.send_message = explode
    pipeline = build(telegram, settings, FakeClassifier(make_result(confidence=0.1)))

    outcome = await handle(pipeline, with_photo=True)

    assert outcome.action is Action.ASKED_HUMAN
    assert logged(settings)[0]["action"] == Action.ASKED_HUMAN.value


async def test_a_text_only_expense_command_reaches_the_classifier_without_an_image(
    telegram, settings
):
    classifier = FakeClassifier()
    pipeline = build(telegram, settings, classifier)

    await handle(pipeline, text="/expense 500k transport for Wayan, no receipt")

    image, caption = classifier.calls[0]
    assert image is None
    assert "transport" in caption


async def test_what_the_bot_says_is_logged_against_the_message_it_answered(settings, telegram):
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="unreadable", expense=None)
    )
    pipeline = build(telegram, settings, classifier)

    await handle(pipeline, with_photo=True, message_id=100)

    said = [row for row in logged_everything(settings) if row["action"] == "bot_said"]
    assert len(said) == 1
    assert said[0]["message_id"] == telegram.last_question_id
    assert said[0]["body"] == telegram.sent[0][1]
    assert said[0]["detail"] == "reply to 100"
    assert said[0]["sender"] == "bot"
    # The question itself is still recorded against the receipt it was about.
    assert [row["question_message_id"] for row in logged(settings)] == [telegram.last_question_id]


async def test_a_bot_message_is_never_an_open_question(settings, telegram, stores):
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="unreadable", expense=None)
    )
    pipeline = build(telegram, settings, classifier)
    await handle(pipeline, with_photo=True, message_id=100)

    open_ones = await pipeline._log.open_questions(datetime.now(UTC) - timedelta(hours=1))

    assert [record.message_id for record in open_ones] == [100]


async def test_a_failure_to_log_what_was_said_does_not_lose_the_reply(settings, telegram):
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="unreadable", expense=None)
    )
    pipeline = build(telegram, settings, classifier)
    real_record = pipeline._log.record

    async def refuse_bot_lines(record):
        if record.action.value == "bot_said":
            raise RuntimeError("sheet unavailable")
        await real_record(record)

    pipeline._log.record = refuse_bot_lines

    await handle(pipeline, with_photo=True, message_id=100)

    assert len(telegram.sent) == 1
    assert logged(settings)[0]["question_message_id"] == telegram.last_question_id
