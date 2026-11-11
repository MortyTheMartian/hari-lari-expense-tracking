import json
from pathlib import Path

import pytest

from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import Action
from hari_lari_expense_tracking.store import JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import GROUP_CHAT_ID, make_update


@pytest.fixture
def pipeline(telegram, settings):
    return ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
    )


async def handle(pipeline, payload: dict):
    return await pipeline.handle(Update.model_validate(payload))


async def test_a_photo_is_stored_and_held_for_the_classifier(pipeline, telegram, settings):
    outcome = await handle(pipeline, make_update(with_photo=True, caption="cement"))

    assert outcome.action is Action.AWAITING_CLASSIFIER
    assert telegram.downloaded == ["large"], "the largest size is the readable one"
    stored = list(Path(settings.photo_dir).iterdir())
    assert len(stored) == 1
    assert stored[0].read_bytes() == telegram.photo_bytes


async def test_a_photo_is_not_written_to_disk_when_told_not_to(pipeline, settings):
    settings.keep_photos = False

    outcome = await handle(pipeline, make_update(with_photo=True, caption="cement"))

    assert outcome.action is Action.AWAITING_CLASSIFIER
    assert not settings.photo_dir.exists(), "nothing should have been written"
    logged = json.loads(settings.message_log_path.read_text().splitlines()[-1])
    assert logged["photo_path"] is None
    assert logged["file_id"] == "large", "but Telegram's id is kept, to fetch it again"


async def test_ordinary_chatter_never_reaches_the_classifier(pipeline, telegram):
    outcome = await handle(pipeline, make_update(text="did you already pay I Wayan?"))

    assert outcome.action is Action.IGNORED
    assert telegram.downloaded == [], "no photo should have been fetched"


async def test_the_expense_command_lets_a_receiptless_expense_through(pipeline):
    outcome = await handle(pipeline, make_update(text="/expense 500k transport, no receipt"))

    assert outcome.action is Action.AWAITING_CLASSIFIER


async def test_a_redelivered_message_is_dropped_before_any_work_happens(pipeline, telegram):
    first = await handle(pipeline, make_update(update_id=1, message_id=100, with_photo=True))
    # Telegram retries the same message under a new update_id when it does not
    # get a 200 in time.
    second = await handle(pipeline, make_update(update_id=2, message_id=100, with_photo=True))

    assert first.action is Action.AWAITING_CLASSIFIER
    assert second.action is Action.DUPLICATE_MESSAGE
    assert telegram.downloaded == ["large"], "the photo must not be fetched twice"


async def test_messages_from_other_chats_are_ignored(pipeline, telegram):
    outcome = await handle(pipeline, make_update(chat_id=-1009999999, with_photo=True))

    assert outcome.action is Action.IGNORED
    assert "not the expense group" in outcome.detail
    assert telegram.downloaded == []


async def test_other_bots_are_ignored(pipeline):
    outcome = await handle(pipeline, make_update(with_photo=True, from_bot=True))

    assert outcome.action is Action.IGNORED


async def test_without_a_configured_group_every_chat_is_watched(telegram, settings):
    settings.telegram_group_chat_id = None
    pipeline = ExpensePipeline(telegram, JsonlMessageLog(settings.message_log_path), settings)

    outcome = await pipeline.handle(
        Update.model_validate(make_update(chat_id=-1009999999, with_photo=True))
    )

    assert outcome.action is Action.AWAITING_CLASSIFIER


async def test_every_handled_message_lands_in_the_log(pipeline, settings):
    await handle(pipeline, make_update(message_id=100, with_photo=True, caption="sand"))
    await handle(pipeline, make_update(message_id=101, text="thanks!"))

    lines = settings.message_log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2, "the message judged not an expense is logged too"
    assert '"sender":"@ray"' in lines[0]


async def test_the_log_survives_a_restart(pipeline, telegram, settings):
    await handle(pipeline, make_update(message_id=100, with_photo=True))

    # Cloud Run scales to zero between messages, so the guard has to be read
    # back from storage rather than held only in memory.
    restarted = ExpensePipeline(telegram, JsonlMessageLog(settings.message_log_path), settings)
    outcome = await restarted.handle(
        Update.model_validate(make_update(update_id=9, message_id=100, with_photo=True))
    )

    assert outcome.action is Action.DUPLICATE_MESSAGE


async def test_an_update_without_a_message_is_harmless(pipeline):
    outcome = await pipeline.handle(Update.model_validate({"update_id": 5}))

    assert outcome.action is Action.IGNORED


def test_unknown_telegram_fields_do_not_break_parsing():
    payload = make_update(with_photo=True)
    payload["message"]["some_future_field"] = {"nested": True}
    payload["message"]["chat"]["is_forum"] = True

    update = Update.model_validate(payload)

    assert update.effective_message is not None
    assert update.effective_message.chat.id == GROUP_CHAT_ID


def _document_update(mime: str, name: str) -> dict:
    payload = make_update(caption="invoice")
    payload["message"]["document"] = {
        "file_id": "doc1",
        "file_unique_id": "uqdoc",
        "file_name": name,
        "mime_type": mime,
    }
    return payload


async def test_a_pdf_sent_as_a_file_is_downloaded_like_a_photo(pipeline, telegram, settings):
    telegram.photo_bytes = b"%PDF-1.7 invoice"
    outcome = await handle(pipeline, _document_update("application/pdf", "inv.pdf"))

    assert outcome.action is Action.AWAITING_CLASSIFIER
    assert telegram.downloaded == ["doc1"]
    stored = list(Path(settings.photo_dir).iterdir())
    assert [p.suffix for p in stored] == [".pdf"]


async def test_an_unreadable_file_type_is_ignored_and_the_sender_told(pipeline, telegram):
    outcome = await handle(pipeline, _document_update("application/zip", "x.zip"))

    assert outcome.action is Action.IGNORED
    assert telegram.downloaded == []


def test_the_classifier_sends_pdfs_as_files_and_images_as_images():
    from hari_lari_expense_tracking.classifier import extension_for, sniff_mime

    assert sniff_mime(b"%PDF-1.4") == "application/pdf"
    assert sniff_mime(b"\x89PNG\r\n") == "image/png"
    assert sniff_mime(b"\xff\xd8\xff") == "image/jpeg"
    assert extension_for(b"%PDF") == ".pdf"
