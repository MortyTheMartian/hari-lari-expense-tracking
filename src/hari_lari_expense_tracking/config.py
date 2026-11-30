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
    # Reasoning tokens are spent from this same budget, so a hard photo can
    # exhaust it and truncate the answer. Generous because unused room is free:
    # only the tokens actually produced are billed, and the worst real photo so
    # far used 1672. At this model's output rate the whole budget is half a cent.
    openai_max_output_tokens: int = 10_000

    confidence_threshold: float = Field(
        default=0.75,
        description="Below this, the bot asks rather than writes. Raise it if wrong "
        "rows appear, lower it if it asks too often.",
    )

    google_sheet_id: str = Field(
        default="",
        description="From the spreadsheet URL: docs.google.com/spreadsheets/d/<this>/edit",
    )
    google_service_account_file: Path = Field(
        default=Path("service-account.json"),
        description="The JSON key. Share the sheet with this account's email as Editor.",
    )
    google_service_account_json: str = Field(
        default="",
        description="The key's contents instead of a path, for Cloud Run and Secret Manager.",
    )

    recipient_aliases_file: Path = Path("config/recipient_aliases.csv")

    data_dir: Path = Path("data")

    keep_photos: bool = Field(
        default=True,
        description="Whether to write each photo to data/photos/. Telegram's file_id is "
        "logged either way and is what a later correction re-downloads, so the local "
        "copy is a convenience for development. Set false on Cloud Run, whose "
        "filesystem is memory and would count every JPEG against the instance limit.",
    )

    allow_local_stores: bool = Field(
        default=False,
        description="Let the webhook server run without a spreadsheet, writing JSONL under "
        "data/ instead. For development only: on Cloud Run those files vanish with the "
        "instance, so the server refuses to start without a reachable sheet unless this is set.",
    )

    cloud_tasks_queue: str = Field(
        default="",
        description="projects/<project>/locations/<region>/queues/<queue>. When set, the "
        "webhook queues each update there and answers Telegram at once, and Cloud Tasks "
        "posts it back to /telegram/process. Blank handles each update inside the webhook "
        "call, which is what a local server needs.",
    )
    public_url: str = Field(
        default="",
        description="This service's own https address, which Cloud Tasks calls back. "
        "Required with CLOUD_TASKS_QUEUE.",
    )

    @field_validator("telegram_group_chat_id", "telegram_owner_chat_id", mode="before")
    @classmethod
    def _blank_is_unset(cls, value: object) -> object:
        """Both ids are discovered by running the bot, so .env ships them empty."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("telegram_group_chat_id")
    @classmethod
    def _group_ids_are_negative(cls, value: int | None) -> int | None:
        """Catch a dropped minus sign, which otherwise just ignores every expense.

        Group and supergroup ids are always negative. A positive one matches no
        chat, so the bot would keep polling happily and file nothing.
        """
        if value is not None and value > 0:
            raise ValueError(
                f"TELEGRAM_GROUP_CHAT_ID={value} is positive, but group ids are "
                f"negative. It is probably meant to be -{value}."
            )
        return value

    @property
    def photo_dir(self) -> Path:
        return self.data_dir / "photos"

    @property
    def message_log_path(self) -> Path:
        return self.data_dir / "message_log.jsonl"

    @property
    def expenses_path(self) -> Path:
        return self.data_dir / "expenses.jsonl"

    @property
    def missing_for_sheet(self) -> str | None:
        """Which half of the Google setup is absent, or None when both are there.

        Worth naming, because the credentials are a path: the variable can be
        set in .env while the file it points at does not exist.
        """
        if not self.google_sheet_id:
            return "GOOGLE_SHEET_ID is not set"
        if self.google_service_account_json or self.google_service_account_file.exists():
            return None
        return f"{self.google_service_account_file} does not exist"

    @property
    def has_sheet(self) -> bool:
        """Whether the real spreadsheet is reachable, or local files stand in."""
        return self.missing_for_sheet is None


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]
