import pytest

from hari_lari_expense_tracking.config import Settings

GROUP_CHAT_ID = -1002223334445
OWNER_CHAT_ID = 777001


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        telegram_bot_token="123:TEST",
        telegram_webhook_secret="a-shared-secret",
        telegram_group_chat_id=GROUP_CHAT_ID,
        telegram_owner_chat_id=OWNER_CHAT_ID,
        data_dir=tmp_path,
    )


class FakeTelegram:
    """Stands in for the Bot API: records what was sent, returns fixed photos."""

    def __init__(self, photo_bytes: bytes = b"\xff\xd8\xff-jpeg-bytes") -> None:
        self.photo_bytes = photo_bytes
        self.downloaded: list[str] = []
        self.sent: list[tuple[int, str]] = []

    async def download_photo(self, file_id: str) -> bytes:
        self.downloaded.append(file_id)
        return self.photo_bytes

    async def send_message(self, chat_id: int, text: str, reply_to_message_id=None):
        self.sent.append((chat_id, text))
        return None


@pytest.fixture
def telegram() -> FakeTelegram:
    return FakeTelegram()


def make_update(
    *,
    update_id: int = 1,
    message_id: int = 100,
    chat_id: int = GROUP_CHAT_ID,
    text: str | None = None,
    caption: str | None = None,
    with_photo: bool = False,
    from_bot: bool = False,
) -> dict:
    """A Telegram update shaped the way the real API sends one."""
    message: dict = {
        "message_id": message_id,
        "date": 1793000000,
        "chat": {"id": chat_id, "type": "supergroup", "title": "Hari Lari Expenses"},
        "from": {
            "id": 555,
            "is_bot": from_bot,
            "first_name": "Ray",
            "username": "ray",
        },
    }
    if text is not None:
        message["text"] = text
    if caption is not None:
        message["caption"] = caption
    if with_photo:
        message["photo"] = [
            {"file_id": "small", "file_unique_id": "uq1", "width": 90, "height": 120},
            {"file_id": "large", "file_unique_id": "uq1", "width": 1280, "height": 1706},
        ]
    return {"update_id": update_id, "message": message}
