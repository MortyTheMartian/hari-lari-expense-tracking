from hari_lari_expense_tracking.config import Settings


def _settings(monkeypatch, **env: str) -> Settings:
    """Build Settings from the environment alone, ignoring any local .env."""
    for key in (
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_WEBHOOK_SECRET",
        "TELEGRAM_GROUP_CHAT_ID",
        "TELEGRAM_OWNER_CHAT_ID",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:TEST")
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)  # type: ignore[call-arg]


def test_blank_chat_ids_mean_unset(monkeypatch):
    """.env ships both ids empty, because you run the bot to discover them."""
    settings = _settings(
        monkeypatch,
        TELEGRAM_GROUP_CHAT_ID="",
        TELEGRAM_OWNER_CHAT_ID="   ",
    )
    assert settings.telegram_group_chat_id is None
    assert settings.telegram_owner_chat_id is None


def test_chat_ids_are_read_when_present(monkeypatch):
    settings = _settings(
        monkeypatch,
        TELEGRAM_GROUP_CHAT_ID="-1002223334445",
        TELEGRAM_OWNER_CHAT_ID="777001",
    )
    assert settings.telegram_group_chat_id == -1002223334445
    assert settings.telegram_owner_chat_id == 777001
