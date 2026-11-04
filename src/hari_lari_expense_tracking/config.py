"""Settings, read from the environment or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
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
    openai_model: str = "gpt-6-luna"
    openai_reasoning_effort: str = Field(
        default="medium",
        description="Reasoning tokens bill at the output rate and do not show up in "
        "the answer, so this is the main lever on cost per expense.",
    )
    openai_max_output_tokens: int = 2000

    confidence_threshold: float = Field(
        default=0.75,
        description="Below this, the bot asks rather than writes. Raise it if wrong "
        "rows appear, lower it if it asks too often.",
    )

    data_dir: Path = Path("data")

    @field_validator("telegram_group_chat_id", "telegram_owner_chat_id", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Both ids are discovered by running the bot, so .env ships them empty."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def photo_dir(self) -> Path:
        return self.data_dir / "photos"

    @property
    def message_log_path(self) -> Path:
        return self.data_dir / "message_log.jsonl"


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
