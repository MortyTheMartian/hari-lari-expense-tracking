"""Settings, read from the environment or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telegram_bot_token: str = Field(description="From @BotFather.")
    telegram_webhook_secret: str = Field(
        default="",
        description="Echoed back by Telegram in X-Telegram-Bot-Api-Secret-Token. "
        "Without it, anyone who finds the URL can post expenses into the sheet.",
    )
    telegram_group_chat_id: int | None = Field(
        default=None,
        description="The expense group. Messages from any other chat are ignored. "
        "Run `expense-bot poll` and send a message to learn the id.",
    )
    telegram_owner_chat_id: int | None = Field(
        default=None,
        description="Where to ask for a decision. Send the bot /start in a private "
        "chat first, because a bot may not open a conversation itself.",
    )

    openai_api_key: str = ""
    openai_model: str = "gpt-5"

    data_dir: Path = Path("data")

    @property
    def photo_dir(self) -> Path:
        return self.data_dir / "photos"

    @property
    def message_log_path(self) -> Path:
        return self.data_dir / "message_log.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
