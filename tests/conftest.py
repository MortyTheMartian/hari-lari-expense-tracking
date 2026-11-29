import os
from datetime import datetime, time, timedelta

import pytest

from hari_lari_expense_tracking.brief import (
    Brief,
    Intent,
    Item,
    RefersTo,
    Relation,
    Role,
    SpeechAct,
)
from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.classifier import ClassificationResult
from hari_lari_expense_tracking.config import Settings
from hari_lari_expense_tracking.pricing import Usage
from hari_lari_expense_tracking.replies import find_amounts
from hari_lari_expense_tracking.schema import (
    LOCAL_TZ,
    Classification,
    Currency,
    DocumentType,
    ExtractedExpense,
    MessageKind,
    PaymentMethod,
)
from hari_lari_expense_tracking.store import JsonlExpenseStore, JsonlMessageLog
from hari_lari_expense_tracking.telegram import Message
from hari_lari_expense_tracking.understand import Conversation, ReadBy, Reading

GROUP_CHAT_ID = -1002223334445
OWNER_CHAT_ID = 777001

# The fixtures are one evening in the group, and which evening it was must not
# matter. Pinning it to 4 November 2026 is what rotted the suite: the messages
# stayed on that date while anything taken from the clock moved on, until a
# bill rebuilt from the log was dated the day the suite ran, days after the
# transfer reimbursing it, and the batch of five stopped settling. Every date
# the fixtures carry is an offset from the day the suite runs.
TODAY = datetime.now(LOCAL_TZ).date()

# As Telegram sends it: seconds since the epoch, 14:30 local.
SENT_AT = int(datetime.combine(TODAY, time(14, 30), tzinfo=LOCAL_TZ).timestamp())


def days_ago(days: int) -> str:
    """A document date that many days before the fixtures' own day."""
    return (TODAY - timedelta(days=days)).isoformat()


def make_expense(**overrides) -> ExtractedExpense:
    fields = {
        "document_date": days_ago(0),
        "category_1": Category1.CONSTRUCTION,
        "category_2": Category2.CONSTRUCTION_MATERIALS,
        "category_3": None,
        "description": "cement and sand",
        "recipient": "I Wayan Test",
        "currency": Currency.IDR,
        "amount": 102_500.0,
        "payment_method": PaymentMethod.BANK_TRANSFER,
        "transfer_txn_id": "TRX-9981",
    }
    return ExtractedExpense(**(fields | overrides))


def make_result(
    kind: MessageKind = MessageKind.EXPENSE,
    confidence: float = 0.95,
    expense: ExtractedExpense | None = None,
    note: str = "A bank transfer receipt with a legible total.",
    cost_tokens: tuple[int, int] = (1700, 450),
    document_type: DocumentType | None = None,
    covers_several: bool = False,
    amount_in_doubt: bool = False,
) -> ClassificationResult:
    if kind is MessageKind.EXPENSE and expense is None:
        expense = make_expense()
    if document_type is None:
        document_type = (
            DocumentType.TRANSFER_RECEIPT if kind is MessageKind.EXPENSE else DocumentType.NONE
        )
    return ClassificationResult(
        classification=Classification(
            kind=kind,
            document_type=document_type,
            confidence=confidence,
            note=note,
            expense=expense,
            covers_several=covers_several,
            amount_in_doubt=amount_in_doubt,
        ),
        usage=Usage(
            model="gpt-6-luna",
            input_tokens=cost_tokens[0],
            cached_input_tokens=0,
            output_tokens=cost_tokens[1],
            reasoning_tokens=200,
        ),
    )


class FakeClassifier:
    """Returns a prepared verdict and remembers what it was asked."""

    def __init__(self, result: ClassificationResult | None = None) -> None:
        self.result = result or make_result()
        self.calls: list[tuple[bytes | None, str]] = []
        # Kept apart from `calls` so the caption can be asserted as the sender wrote it.
        self.neighbours: list[str] = []
        self.expected: list[str] = []

    async def __call__(
        self, image: bytes | None, caption: str, neighbours: str = "", expected: str = ""
    ) -> ClassificationResult:
        self.calls.append((image, caption))
        self.neighbours.append(neighbours)
        self.expected.append(expected)
        return self.result


def item(
    amount_idr: int | None,
    what: str | None = None,
    *,
    role: Role = Role.UNKNOWN,
    the_rest: bool = False,
    count: int = 1,
    vendor: str | None = None,
    percent: float | None = None,
) -> Item:
    return Item(
        amount_idr=amount_idr,
        the_rest=the_rest,
        percent=percent,
        count=count,
        vendor_hint=vendor,
        category_hint=what,
        role=role,
    )


def make_brief(
    *,
    speech_act: SpeechAct = SpeechAct.ANSWER,
    intent: Intent | None = Intent.AGREES,
    about: int | None = None,
    items: list[Item] | None = None,
    confidence: float = 0.9,
    note: str = "",
    **changes,
) -> Brief:
    """A Brief as the model would return it, saying only what a test needs."""
    fields = {
        "speech_act": speech_act,
        "refers_to": RefersTo(message_id=about, expense_id=None, description=None),
        "declared_count": None,
        "items": items or [],
        "stated_date": None,
        "relation": Relation.UNSTATED,
        "directives": [],
        "intent": intent,
        "confidence": confidence,
        "note": note,
    }
    return Brief(**(fields | changes))


class FakeUnderstander:
    """Reads a message the way the model is asked to.

    The default is deliberately literal rather than clever, and refuses
    anything it cannot be sure of, so that a test which depends on a sentence
    being understood has to say what the reading is. Inferring meaning is the
    model's job and the point of not pretending a double can do it.

    A caption is read as describing its photo and claiming nothing, and does
    not use up a prepared reading, which belongs to the typed answers. What a
    caption claims beyond that is given in `captions`, taken in turn.
    """

    AGREEMENT = ("same expense", "belong", "that is the one")

    def __init__(
        self,
        brief: Brief | None = None,
        readings: list[Brief] | None = None,
        captions: list[Brief] | None = None,
    ) -> None:
        self.brief = brief
        # Taken in turn, for an exchange that needs the same words read
        # differently the second time.
        self.readings = list(readings or [])
        self.captions = list(captions or [])
        self.calls: list[Conversation] = []

    async def __call__(self, conversation: Conversation) -> Reading:
        self.calls.append(conversation)
        if conversation.has_photo and self.captions:
            brief = self.captions.pop(0)
        elif conversation.has_photo:
            brief = make_brief(speech_act=SpeechAct.NEW_DOCUMENTS, intent=None)
        elif self.readings:
            brief = self.readings.pop(0)
        else:
            brief = self.brief or self._literally(conversation)
        return Reading(brief, make_usage(), ReadBy.MODEL)

    def _literally(self, conversation: Conversation) -> Brief:
        said = conversation.said
        figures = find_amounts(said)
        lowered = said.casefold()
        about = conversation.questions[0].message_id if conversation.questions else None
        if len(figures) == 1:
            return make_brief(
                intent=Intent.CORRECTS_THE_READING,
                about=about,
                items=[item(figures[0])],
                confidence=0.95,
            )
        if any(phrase in lowered for phrase in self.AGREEMENT):
            return make_brief(intent=Intent.AGREES, about=about, confidence=0.95)
        # Left with an empty note so the pipeline's own wording is what gets asserted.
        return make_brief(speech_act=SpeechAct.CHATTER, intent=None, about=about, confidence=0.1)


def make_usage(model: str = "gpt-6-luna") -> Usage:
    return Usage(
        model=model,
        input_tokens=600,
        cached_input_tokens=400,
        output_tokens=90,
        reasoning_tokens=40,
    )


@pytest.fixture
def stores(settings):
    """A message log and an expense store on disk, under the test's own dir."""
    return (
        JsonlMessageLog(settings.data_dir / "log.jsonl"),
        JsonlExpenseStore(settings.data_dir / "expenses.jsonl"),
    )


@pytest.fixture(autouse=True)
def seal_off_real_config(monkeypatch):
    """Keep the developer's own .env out of every test.

    Settings fills anything a test leaves unset from .env, so once that file
    was complete the suite picked up the real spreadsheet and the real API key
    and went looking for a MessageLog tab in live data. Tests must not be able
    to reach either, whatever a fixture forgets to override.
    """
    monkeypatch.setitem(Settings.model_config, "env_file", None)
    leaky = [
        name
        for name in os.environ
        if name.startswith(("TELEGRAM_", "OPENAI_", "GOOGLE_", "EXPENSE_"))
    ]
    for name in leaky:
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        telegram_bot_token="123:TEST",
        telegram_webhook_secret="a-shared-secret",
        telegram_group_chat_id=GROUP_CHAT_ID,
        telegram_owner_chat_id=OWNER_CHAT_ID,
        data_dir=tmp_path,
        google_sheet_id="",
        google_service_account_file=tmp_path / "no-such-key.json",
        allow_local_stores=True,
    )


class FakeTelegram:
    """Stands in for the Bot API: records what was sent, returns fixed photos."""

    def __init__(self, photo_bytes: bytes = b"\xff\xd8\xff-jpeg-bytes") -> None:
        self.photo_bytes = photo_bytes
        self.downloaded: list[str] = []
        self.sent: list[tuple[int, str]] = []
        self.replies_to: list[int | None] = []
        self._next_message_id = 500

    async def download_photo(self, file_id: str) -> bytes:
        self.downloaded.append(file_id)
        return self.photo_bytes

    async def send_message(self, chat_id: int, text: str, reply_to_message_id=None) -> Message:
        """Returns the sent message, as the Bot API does.

        Its id is what an answer replies to, so a double that returned nothing
        would hide the whole reply path.
        """
        self.sent.append((chat_id, text))
        self.replies_to.append(reply_to_message_id)
        self._next_message_id += 1
        return Message(
            message_id=self._next_message_id,
            date=0,
            chat={"id": chat_id},
            text=text,
        )

    @property
    def last_question_id(self) -> int:
        return self._next_message_id

    def texts_to(self, chat_id: int) -> list[str]:
        return [text for sent_to, text in self.sent if sent_to == chat_id]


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
    reply_to: int | None = None,
    sent_days_ago: int = 0,
    sent_minutes_later: int = 0,
) -> dict:
    """A Telegram update shaped the way the real API sends one.

    `sent_days_ago` puts the message on an earlier day, which is how a photo
    taken on Tuesday and discussed on Friday can be told apart at all.
    `sent_minutes_later` moves it on within the afternoon, for anything that
    waits by the group's clock.
    """
    message: dict = {
        "message_id": message_id,
        # 14:30 in Bali on the same day the fixture documents carry. A bill
        # with no receipt is dated by the day it reached the group, so a
        # message date adrift from the document date makes the two unmatchable.
        "date": SENT_AT - sent_days_ago * 86_400 + sent_minutes_later * 60,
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
    if reply_to is not None:
        # Telegram does not nest this any further, which is the reason the
        # bot has to remember which message each question was asked as.
        message["reply_to_message"] = {
            "message_id": reply_to,
            "date": SENT_AT,
            "chat": {"id": chat_id, "type": "supergroup"},
        }
    return {"update_id": update_id, "message": message}
