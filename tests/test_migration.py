"""A basic group becoming a supergroup changes its chat id.

After that the old id receives nothing, so a bot still watching it looks
perfectly healthy while silently recording no expenses at all. These cover
noticing it, and the permalinks that only a supergroup has.
"""

import pytest
from pydantic import ValidationError

from hari_lari_expense_tracking.cli import _announce_chat
from hari_lari_expense_tracking.config import Settings
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import Action
from hari_lari_expense_tracking.sheets import telegram_message_url
from hari_lari_expense_tracking.store import JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update, supports_permalinks

from .conftest import GROUP_CHAT_ID, OWNER_CHAT_ID, make_update

OLD_BASIC_GROUP = -5395171507
NEW_SUPERGROUP = -1005395171507


def build(telegram, settings):
    return ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
    )


def migration_from_old_chat() -> dict:
    payload = make_update(chat_id=OLD_BASIC_GROUP, message_id=900)
    payload["message"]["migrate_to_chat_id"] = NEW_SUPERGROUP
    return payload


def migration_in_new_chat() -> dict:
    payload = make_update(chat_id=NEW_SUPERGROUP, message_id=1)
    payload["message"]["migrate_from_chat_id"] = OLD_BASIC_GROUP
    return payload


async def test_the_old_chat_reporting_its_replacement_is_noticed(telegram, settings):
    settings.telegram_group_chat_id = OLD_BASIC_GROUP
    pipeline = build(telegram, settings)

    outcome = await pipeline.handle(Update.model_validate(migration_from_old_chat()))

    assert outcome.action is Action.CHAT_MIGRATED
    assert str(NEW_SUPERGROUP) in outcome.detail


async def test_the_new_chat_announcing_itself_is_noticed_too(telegram, settings):
    """This one arrives from a chat id the filter has never heard of."""
    settings.telegram_group_chat_id = OLD_BASIC_GROUP
    pipeline = build(telegram, settings)

    outcome = await pipeline.handle(Update.model_validate(migration_in_new_chat()))

    assert outcome.action is Action.CHAT_MIGRATED, "the stale filter must not swallow it"
    assert str(NEW_SUPERGROUP) in outcome.detail


async def test_neither_side_of_the_migration_reports_the_dead_id(telegram, settings):
    """Both messages must name the replacement, never the chat being left.

    The new chat's own id is the replacement, so a report built from
    message.chat.id looks right from one side and hands back the dead id from
    the other.
    """
    settings.telegram_group_chat_id = OLD_BASIC_GROUP
    pipeline = build(telegram, settings)

    for payload in (migration_from_old_chat(), migration_in_new_chat()):
        outcome = await pipeline.handle(Update.model_validate(payload))
        assert f"chat {NEW_SUPERGROUP};" in outcome.detail
        assert str(OLD_BASIC_GROUP) not in outcome.detail


def test_the_id_pair_reads_the_same_from_both_sides():
    old = Update.model_validate(migration_from_old_chat()).effective_message
    new = Update.model_validate(migration_in_new_chat()).effective_message

    assert old.migration == (OLD_BASIC_GROUP, NEW_SUPERGROUP)
    assert new.migration == (OLD_BASIC_GROUP, NEW_SUPERGROUP)


async def test_the_owner_is_told_the_new_id(telegram, settings):
    settings.telegram_group_chat_id = OLD_BASIC_GROUP
    pipeline = build(telegram, settings)

    await pipeline.handle(Update.model_validate(migration_from_old_chat()))

    chat_id, text = telegram.sent[0]
    assert chat_id == OWNER_CHAT_ID
    assert str(NEW_SUPERGROUP) in text
    assert "TELEGRAM_GROUP_CHAT_ID" in text


def test_discovery_offers_the_new_id_and_never_the_old(capsys, settings):
    """`poll` prints an .env line, and that line is the one that gets pasted."""
    settings.telegram_group_chat_id = None
    announced: set[int] = set()

    for payload in (migration_in_new_chat(), migration_from_old_chat()):
        message = Update.model_validate(payload).effective_message
        _announce_chat(settings, message, announced)

    printed = capsys.readouterr().out
    assert f"TELEGRAM_GROUP_CHAT_ID={NEW_SUPERGROUP}" in printed
    assert str(OLD_BASIC_GROUP) not in printed
    assert printed.count("TELEGRAM_GROUP_CHAT_ID") == 1, "one migration, one instruction"


async def test_an_ordinary_message_is_not_mistaken_for_a_migration(telegram, settings):
    pipeline = build(telegram, settings)

    outcome = await pipeline.handle(
        Update.model_validate(make_update(chat_id=GROUP_CHAT_ID, with_photo=True))
    )

    assert outcome.action is not Action.CHAT_MIGRATED


def test_only_supergroups_have_linkable_messages():
    assert supports_permalinks(NEW_SUPERGROUP)
    assert not supports_permalinks(OLD_BASIC_GROUP)
    assert not supports_permalinks(555), "a private chat"


def test_a_basic_group_expense_has_no_evidence_link():
    """Worth knowing rather than discovering as a column of blanks later."""
    assert telegram_message_url(OLD_BASIC_GROUP, 42) is None
    assert telegram_message_url(NEW_SUPERGROUP, 42) == "https://t.me/c/5395171507/42"


def test_a_positive_group_id_is_rejected():
    """A dropped minus sign is silent: it matches no chat and files nothing."""
    with pytest.raises(ValidationError, match="negative"):
        Settings(telegram_bot_token="x", telegram_group_chat_id=1007654321098)

    assert Settings(telegram_bot_token="x", telegram_group_chat_id=-1007654321098)
