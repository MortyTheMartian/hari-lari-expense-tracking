"""Run a recorded conversation through the real pipeline, offline, and check it.

A prompt or a rule change is judged by what it does to messages that already
went wrong, not by impression. A *case* is a JSON file holding a conversation
(messages, in order, as they reached the group) and what it should have come
to. `expense-bot replay <case>` feeds it to `ExpensePipeline` over in-memory
stores and a fake Telegram, so nothing is written anywhere and nothing is sent.

The model's side is either recorded or live:

- Recorded (the default): every photo carries the readings the classifier gave
  it, and a message may carry the Brief the understander gave it. Free,
  instant and exact, so the same case gives the same result until the code
  changes. That is what makes a difference mean something. A message with no
  recorded Brief is read as if there were no model: a caption claims nothing,
  and typed text is left to the parser.
- Live briefs (`--live-briefs`): the photos keep their recorded readings, and
  the real understander reads every caption and typed message in the context
  the replay has built up. A fraction of a cent a message, and how a change
  to the understanding prompt is tried against history.
- Live (`--live`): the real classifier reads the real photos, fetched from
  Telegram by `file_id`, and the real understander reads the words. It costs
  money and varies run to run, and is how a change to the classifier prompt
  is tried against history. Replies are still not sent.

A case file::

    {
      "name": "335-337-four-bills",
      "description": "what happened, in a sentence",
      "known_failing": "u8-per-bill",              # optional: expected to fail until then
      "chat_id": -1007654321098,                    # optional
      "expenses": [ {ExpenseRecord}, ... ],         # optional: rows already in the books
      "messages": [
        {
          "message_id": 335,
          "date": 1795234157,                       # optional: epoch seconds
          "sender": "MortyTheMartian",
          "caption": "15 November, four bills ...", # or "text" for a message with no photo
          "photo": {"file_id": "AgAC...", "readings": [ {Classification}, ... ]},
          "reply_to_question_about": 335,           # reply to the question the bot asked about 335
          "reply_to": 340,                          # or reply to a message by its id
          "brief": {Brief}                          # what the understander made of the words
        }
      ],
      "expect": {
        "rows": [ {"amount_k_idr": 286, "vendor": "cipta", "bill_sent": true} ],
        "rows_exact": true,                         # no rows beyond these (the default)
        "questions": 0,                             # how many questions the bot asked
        "outcomes": {"335": "created expense"},     # final outcome of a message, by substring
        "no_repeat_question": true                  # the default
      }
    }

The bot's own messages are numbered from a separate range, so the people's
message ids stay as they were in the group. Row fields are compared on what is in
the books at the end, seed rows included, so list those in `expect.rows` as well.
"""

import re
import tempfile
import zlib
from collections import defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .brief import Brief
from .classifier import ClassificationResult
from .config import Settings
from .outcome import Outcome
from .pipeline import ExpensePipeline
from .pricing import Usage
from .schema import Action, Classification, ExpenseRecord
from .store import MemoryExpenseStore, MemoryMessageLog, MessageRecord
from .telegram import Message, Update
from .understand import (
    Conversation,
    ReadBy,
    Reading,
    build_understander,
    cannot_tell,
    checked,
)

DEFAULT_CHAT_ID = -1007654321098
OWNER_CHAT_ID = 999_999
CORPUS_DIR = Path("corpus")

# Seconds between messages when a case does not date them.
DEFAULT_GAP = 30
DEFAULT_START = 1_795_234_000


# --------------------------------------------------------------------------- #
# The case file
# --------------------------------------------------------------------------- #


class _Strict(BaseModel):
    """A typo in a case file should be an error, not a check that quietly never runs."""

    model_config = ConfigDict(extra="forbid")


class CasePhoto(_Strict):
    file_id: str | None = None
    # Taken in turn by each reading of this photo: the first when it arrives,
    # the next when an answer sends it back to the model.
    readings: list[dict[str, Any]] = Field(default_factory=list)


class CaseMessage(_Strict):
    message_id: int
    date: int | None = None
    sender: str = "tester"
    text: str | None = None
    caption: str | None = None
    photo: CasePhoto | None = None
    reply_to: int | None = None
    reply_to_question_about: int | None = None
    brief: dict[str, Any] | None = None


class RowExpect(_Strict):
    """Any field left out is not checked."""

    amount_k_idr: int | None = None
    vendor: str | None = None
    reimbursed_to: str | None = None
    party: str | None = None
    category_1: str | None = None
    category_2: str | None = None
    expense_date: str | None = None
    bill_sent: bool | None = None
    transfer_sent: bool | None = None
    comment_contains: str | None = None

    def matches(self, row: ExpenseRecord) -> bool:
        def has(needle: str | None, haystack: str) -> bool:
            return needle is None or needle.casefold() in haystack.casefold()

        return (
            self.amount_k_idr in (None, row.amount_k_idr)
            and has(self.vendor, row.vendor)
            and has(self.reimbursed_to, row.reimbursed_to)
            and has(self.party, " | ".join(row.parties))
            and self.category_1 in (None, row.category_1.value)
            and self.category_2 in (None, row.category_2.value)
            and self.expense_date
            in (None, row.expense_date.isoformat() if row.expense_date else "")
            and self.bill_sent in (None, row.bill_sent)
            and self.transfer_sent in (None, row.transfer_sent)
            and has(self.comment_contains, row.comment)
        )

    def describe(self) -> str:
        fields = self.model_dump(exclude_none=True)
        return ", ".join(f"{key}={value}" for key, value in fields.items()) or "any row"


class Expect(_Strict):
    rows: list[RowExpect] | None = None
    rows_exact: bool = True
    questions: int | None = None
    outcomes: dict[str, str] = Field(default_factory=dict)
    no_repeat_question: bool = True


class Case(_Strict):
    name: str = ""
    description: str = ""
    known_failing: str | None = None
    chat_id: int = DEFAULT_CHAT_ID
    expenses: list[dict[str, Any]] = Field(default_factory=list)
    messages: list[CaseMessage]
    expect: Expect = Field(default_factory=Expect)


def load_case(path: Path) -> Case:
    case = Case.model_validate_json(path.read_text(encoding="utf-8"))
    return case.model_copy(update={"name": case.name or path.stem})


def find_cases(targets: Iterable[str], corpus: Path = CORPUS_DIR) -> list[Path]:
    """Files named, directories searched, bare names looked up in the corpus."""
    found: list[Path] = []
    for target in targets or [str(corpus)]:
        path = Path(target)
        if path.is_dir():
            found += sorted(path.glob("*.json"))
        elif path.is_file():
            found.append(path)
        elif (corpus / f"{target}.json").is_file():
            found.append(corpus / f"{target}.json")
        else:
            raise FileNotFoundError(f"no case {target!r}, and none at {corpus / target}.json")
    return found


# --------------------------------------------------------------------------- #
# The stand-ins
# --------------------------------------------------------------------------- #


@dataclass
class Sent:
    message_id: int
    chat_id: int
    text: str
    reply_to: int | None


# The bot's own messages are numbered from here. In the group they share one
# sequence with everyone's, but a replay does not send what the original run
# sent, so numbering from the highest message seen would collide with a later
# message of the case. Its own range keeps the people's numbers as they really
# were, gaps included, which is what the pipeline's "a few messages back" looks
# at.
BOT_ID_BASE = 1_000_000


class ReplayTelegram:
    """Numbers and keeps what the bot says instead of sending it.

    `source` is only for fetching photos in a live run; sending always stays
    here, so a replay can never post to the group.
    """

    def __init__(self, source: Any | None = None) -> None:
        self._source = source
        self.sent: list[Sent] = []
        self._counter = BOT_ID_BASE

    async def send_message(self, chat_id: int, text: str, reply_to_message_id: int | None = None):
        self._counter += 1
        self.sent.append(Sent(self._counter, chat_id, text, reply_to_message_id))
        return Message(message_id=self._counter, date=0, chat={"id": chat_id}, text=text)

    async def download_photo(self, file_id: str) -> bytes:
        if self._source is not None:
            return await self._source.download_photo(file_id)
        return f"replay:{file_id}".encode()

    def last_message_about(self, message_id: int) -> int | None:
        for sent in reversed(self.sent):
            if sent.reply_to == message_id:
                return sent.message_id
        return None


class RecordedClassifier:
    """Gives each photo back the readings it was recorded with, in order."""

    def __init__(self, readings: dict[str, list[Classification]]) -> None:
        self._readings = {key: deque(value) for key, value in readings.items()}
        self.missed: list[str] = []

    async def __call__(
        self, image: bytes | None, caption: str, neighbours: str = "", expected: str = ""
    ) -> ClassificationResult:
        key = (image or b"").decode(errors="replace").removeprefix("replay:")
        queue = self._readings.get(key)
        if not queue:
            self.missed.append(f"{key}: {caption[:60]!r}")
            raise LookupError(f"no recorded reading left for photo {key}")
        return ClassificationResult(queue.popleft(), Usage("recorded", 0, 0, 0, 0))


class RecordedUnderstander:
    """Gives a message the Brief it was recorded with, held to its text as the model's is."""

    def __init__(self) -> None:
        self.brief: Brief | None = None
        self.missed: list[str] = []

    def expect(self, brief: Brief | None) -> None:
        self.brief = brief

    async def __call__(self, conversation: Conversation) -> Reading:
        usage = Usage("recorded", 0, 0, 0, 0)
        if self.brief is None:
            # A caption with nothing recorded loses only what it would tell the
            # later stages, since the photo is read regardless; typed text with
            # nothing recorded may be an answer that will now go unread.
            if not conversation.has_photo:
                self.missed.append(conversation.said[:60])
            note = "no brief was recorded for this message"
            return Reading(cannot_tell(note, conversation.has_photo), usage, ReadBy.FALLBACK)
        brief, doubts = checked(self.brief, conversation)
        self.brief = None
        return Reading(brief, usage, ReadBy.MODEL, tuple(doubts))


# --------------------------------------------------------------------------- #
# Running a case
# --------------------------------------------------------------------------- #


@dataclass
class Delivery:
    message: CaseMessage
    outcome: Outcome | None = None
    error: str | None = None
    said: list[Sent] = field(default_factory=list)


@dataclass
class Asked:
    """One question the bot put to the group."""

    receipt: int
    why: str
    question_message_id: int | None


@dataclass
class ReplayResult:
    case: Case
    live: bool
    deliveries: list[Delivery]
    rows: list[ExpenseRecord]
    records: list[MessageRecord]
    owner_notices: list[Sent]
    warnings: list[str]
    cost_usd: float

    @property
    def asked(self) -> list[Asked]:
        return [
            Asked(record.message_id, record.detail, record.question_message_id)
            for record in self.records
            if record.action is Action.ASKED_HUMAN
            and record.question_message_id is not None
            and not (record.question or {}).get("reminder")
        ]


def _settings(case: Case, live: Settings | None) -> Settings:
    base: dict[str, Any] = {
        "telegram_group_chat_id": case.chat_id,
        "telegram_owner_chat_id": OWNER_CHAT_ID,
        "data_dir": Path(tempfile.gettempdir()) / "expense-bot-replay",
        "keep_photos": False,
        "allow_local_stores": True,
        "google_sheet_id": "",
    }
    if live is not None:
        return live.model_copy(update=base)
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        telegram_bot_token="replay",
        openai_api_key="",
        **base,
    )


def _update(
    case: Case, message: CaseMessage, number: int, date: int, reply_to: int | None
) -> Update:
    raw: dict[str, Any] = {
        "message_id": message.message_id,
        "date": date,
        "chat": {"id": case.chat_id, "type": "supergroup", "title": "replay"},
        "from": {
            "id": zlib.crc32(message.sender.encode()) % 10_000_000,
            "is_bot": False,
            "first_name": message.sender,
            "username": message.sender,
        },
    }
    if message.photo is not None:
        file_id = message.photo.file_id or f"case-{message.message_id}"
        raw["photo"] = [
            {"file_id": f"{file_id}-small", "file_unique_id": file_id, "width": 90, "height": 120},
            {"file_id": file_id, "file_unique_id": file_id, "width": 1280, "height": 1706},
        ]
        caption = message.caption if message.caption is not None else message.text
        if caption is not None:
            raw["caption"] = caption
    elif message.text is not None or message.caption is not None:
        raw["text"] = message.text if message.text is not None else message.caption
    if reply_to is not None:
        raw["reply_to_message"] = {
            "message_id": reply_to,
            "date": date,
            "chat": {"id": case.chat_id, "type": "supergroup"},
        }
    return Update.model_validate({"update_id": number, "message": raw})


async def run_case(
    case: Case, *, live_settings: Settings | None = None, live_briefs: bool = False
) -> ReplayResult:
    """Play every message of a case, in order, and collect what happened.

    `live_settings` makes the run live. With `live_briefs` only the words are
    read live, and the photos keep their recorded readings.
    """
    live = live_settings is not None and not live_briefs
    settings = _settings(case, live_settings)
    telegram: ReplayTelegram
    classifier: Any
    understander: Any
    closers: list[Any] = []

    recorded_readings: dict[str, list[Classification]] = {}
    for message in case.messages:
        if message.photo is not None:
            file_id = message.photo.file_id or f"case-{message.message_id}"
            recorded_readings.setdefault(file_id, []).extend(
                Classification.model_validate(reading) for reading in message.photo.readings
            )

    if live:
        from .classifier import build_classifier
        from .telegram import TelegramClient

        classifier = build_classifier(settings)
        understander = build_understander(settings)
        if classifier is None:
            raise RuntimeError("a live replay needs OPENAI_API_KEY")
        source = TelegramClient(settings.telegram_bot_token)
        closers.append(source.aclose)
        telegram = ReplayTelegram(source)
    else:
        classifier = RecordedClassifier(recorded_readings)
        understander = RecordedUnderstander()
        if live_briefs:
            understander = build_understander(settings)
            if understander is None:
                raise RuntimeError("reading the words live needs OPENAI_API_KEY")
        telegram = ReplayTelegram()

    message_log = MemoryMessageLog()
    expenses = MemoryExpenseStore(ExpenseRecord.model_validate(row) for row in case.expenses)
    pipeline = ExpensePipeline(
        telegram=telegram,  # type: ignore[arg-type]
        message_log=message_log,
        settings=settings,
        classifier=classifier,
        expenses=expenses,
        understander=understander,
    )

    deliveries: list[Delivery] = []
    warnings: list[str] = []
    date = DEFAULT_START
    try:
        for number, message in enumerate(case.messages, start=1):
            date = message.date if message.date is not None else date + DEFAULT_GAP
            reply_to = message.reply_to
            if message.reply_to_question_about is not None:
                reply_to = telegram.last_message_about(message.reply_to_question_about)
                if reply_to is None:
                    # The bot behaves differently now from when this was
                    # recorded, and has nothing to be replied to. Said, and
                    # delivered as plain text so the rest of the case still runs.
                    warnings.append(
                        f"message {message.message_id} replied to the question about "
                        f"{message.reply_to_question_about}, which the bot did not ask"
                    )
            if isinstance(understander, RecordedUnderstander):
                understander.expect(
                    Brief.model_validate(message.brief) if message.brief is not None else None
                )

            before = len(telegram.sent)
            delivery = Delivery(message)
            try:
                delivery.outcome = await pipeline.handle(
                    _update(case, message, number, date, reply_to)
                )
            except Exception as exc:  # noqa: BLE001 - a case reports it, it does not stop on it
                delivery.error = f"{type(exc).__name__}: {exc}"
            delivery.said = telegram.sent[before:]
            deliveries.append(delivery)
    finally:
        for close in closers:
            await close()

    for missed in getattr(classifier, "missed", []):
        warnings.append(f"asked for a reading nobody recorded: {missed}")
    for missed in getattr(understander, "missed", []):
        warnings.append(f"asked to understand a message with no recorded brief: {missed!r}")

    return ReplayResult(
        case=case,
        live=live or live_briefs,
        deliveries=deliveries,
        rows=expenses.rows,
        records=list(message_log.records),
        owner_notices=[sent for sent in telegram.sent if sent.chat_id != case.chat_id],
        warnings=warnings,
        cost_usd=sum(record.cost_usd for record in message_log.records),
    )


# --------------------------------------------------------------------------- #
# Checking the result
# --------------------------------------------------------------------------- #


_DIGITS = re.compile(r"\d+(?:[.,]\d+)*")


def _kind_of_question(why: str) -> str:
    """The reason with its figures removed, so '0.55 below 0.75' and '0.60 below 0.75' agree."""
    return _DIGITS.sub("#", why.casefold()).strip()


def repeated_questions(asked: list[Asked]) -> list[str]:
    """Receipts the bot put the same question about more than once.

    Two asks about one receipt for the same reason are one question asked
    twice, however the second was worded: the first answer, or silence, did not
    change anything the question depends on, so the group is asked to repeat
    itself. A *different* reason is a new question, and is allowed.
    """
    seen: dict[tuple[int, str], int] = defaultdict(int)
    problems = []
    for ask in asked:
        key = (ask.receipt, _kind_of_question(ask.why))
        seen[key] += 1
        if seen[key] == 2:
            problems.append(
                f"message {ask.receipt} was asked about twice for the same reason: {ask.why}"
            )
    return problems


def _assign(wanted: list[RowExpect], rows: list[ExpenseRecord]) -> list[int | None]:
    """Pair each expectation with a distinct row, by augmenting paths.

    A greedy pass can use up the one row a stricter expectation needed, so each
    expectation is allowed to take over a row that another could do without.
    """
    owner: dict[int, int] = {}

    def place(want: int, tried: set[int]) -> bool:
        for index, row in enumerate(rows):
            if index in tried or not wanted[want].matches(row):
                continue
            tried.add(index)
            if index not in owner or place(owner[index], tried):
                owner[index] = want
                return True
        return False

    for want in range(len(wanted)):
        place(want, set())
    by_want = {want: index for index, want in owner.items()}
    return [by_want.get(want) for want in range(len(wanted))]


def check(result: ReplayResult) -> list[str]:
    """What the case expected that did not happen. Empty means it passed."""
    expect = result.case.expect
    problems: list[str] = []

    for delivery in result.deliveries:
        if delivery.error:
            problems.append(f"message {delivery.message.message_id} failed: {delivery.error}")

    if expect.rows is not None:
        assigned = _assign(expect.rows, result.rows)
        for want, index in zip(expect.rows, assigned, strict=True):
            if index is None:
                problems.append(f"no row matches: {want.describe()}")
        used = {index for index in assigned if index is not None}
        if expect.rows_exact:
            for index, row in enumerate(result.rows):
                if index not in used:
                    problems.append(
                        f"unexpected row {row.expense_id}: {row.amount_k_idr} k IDR, "
                        f"{row.vendor or row.reimbursed_to or 'no party'}"
                    )

    if expect.questions is not None and len(result.asked) != expect.questions:
        problems.append(
            f"expected {expect.questions} question(s), the bot asked {len(result.asked)}"
        )

    for message_id, wanted_outcome in expect.outcomes.items():
        final = [
            d.outcome
            for d in result.deliveries
            if d.message.message_id == int(message_id) and d.outcome
        ]
        got = str(final[-1]) if final else "(no outcome)"
        if wanted_outcome.casefold() not in got.casefold():
            problems.append(f"message {message_id}: expected {wanted_outcome!r}, got {got!r}")

    if expect.no_repeat_question:
        problems += repeated_questions(result.asked)

    return problems


# --------------------------------------------------------------------------- #
# Saying what happened
# --------------------------------------------------------------------------- #


def _clip(text: str, width: int = 90) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= width else one_line[: width - 1] + "…"


def brief_line(brief: dict[str, Any]) -> str:
    """A Brief from a trace, in one line: who it is for and what it claims."""
    parts = [f"{brief.get('read_by', '?')}: {brief.get('speech_act')}"]
    if brief.get("intent"):
        parts.append(f"intent={brief['intent']}")
    refers_to = brief.get("refers_to") or {}
    if refers_to.get("message_id") or refers_to.get("expense_id"):
        parts.append(f"about={refers_to.get('message_id') or refers_to.get('expense_id')}")
    if brief.get("declared_count") is not None:
        parts.append(f"count={brief['declared_count']}")

    def item_text(item: dict[str, Any]) -> str:
        amount = item.get("amount_idr")
        if amount is not None:
            text = str(amount)
        elif item.get("the_rest"):
            text = "rest"
        elif item.get("percent") is not None:
            text = f"{item['percent']:g}%"
        else:
            text = "?"
        if item.get("count", 1) != 1:
            text += f"x{item['count']}"
        return f"{text}/{item.get('role', '?')}"

    items = [item_text(item) for item in brief.get("items") or []]
    if items:
        parts.append("items=[" + ", ".join(items) + "]")
    if brief.get("stated_date"):
        parts.append(f"date={brief['stated_date']}")
    if brief.get("relation") not in (None, "unstated"):
        parts.append(f"relation={brief['relation']}")
    for directive in brief.get("directives") or []:
        count = f"({directive['count']})" if directive.get("count") else ""
        parts.append(f"do={directive.get('kind')}{count}")
    parts.append(f"conf={brief.get('confidence')}")
    line = " ".join(parts)
    for doubt in brief.get("doubts") or []:
        line += f"\n        doubt: {doubt}"
    return line


def _brief_of(result: ReplayResult, message_id: int) -> dict[str, Any] | None:
    # Matched on the trace's own message, because a replay of another receipt
    # is recorded under that receipt with the trace of the message that set it off.
    for record in reversed(result.records):
        if record.trace and record.trace.get("message_id") == message_id:
            return record.trace.get("brief")
    return None


def report(result: ReplayResult, problems: list[str], *, verbose: bool = True) -> str:
    case = result.case
    mode = "live" if result.live else "recorded"
    lines = [f"{case.name}  ({mode})"]
    if case.description:
        lines.append(f"  {case.description}")
    if verbose:
        for delivery in result.deliveries:
            message = delivery.message
            kind = "photo" if message.photo else "text"
            said = message.caption or message.text or ""
            lines.append(f"\n  #{message.message_id} @{message.sender} [{kind}] {_clip(said)}")
            brief = _brief_of(result, message.message_id)
            if brief is not None and brief.get("read_by") != "fallback":
                lines.append(f"      brief {brief_line(brief)}")
            if delivery.error:
                lines.append(f"      ERROR {delivery.error}")
            if delivery.outcome:
                lines.append(f"      -> {_clip(str(delivery.outcome), 110)}")
            for sent in delivery.said:
                target = "owner" if sent.chat_id != case.chat_id else f"reply to {sent.reply_to}"
                lines.append(f"      bot #{sent.message_id} ({target}): {_clip(sent.text, 110)}")
        lines.append("\n  rows in the books:")
        if not result.rows:
            lines.append("      (none)")
        for row in result.rows:
            held = ("bill " if row.bill_sent else "") + ("transfer" if row.transfer_sent else "")
            lines.append(
                f"      {row.expense_id}  {row.expense_date}  {row.amount_k_idr:>6} k  "
                f"{_clip(row.vendor or row.reimbursed_to, 28):<28} {held.strip():<14} "
                f"{row.category_1.value} / {row.category_2.value}"
            )
        lines.append(f"  questions asked: {len(result.asked)}")
        if result.live:
            lines.append(f"  model cost: ${result.cost_usd:.5f}")
    for warning in result.warnings:
        lines.append(f"  warning: {warning}")
    if problems:
        lines.append("")
        lines += [f"  FAIL {problem}" for problem in problems]
    return "\n".join(lines)


def verdict(case: Case, problems: list[str]) -> str:
    """PASS, FAIL, XFAIL (failing as announced) or XPASS (passing though announced failing)."""
    if case.known_failing:
        return "XFAIL" if problems else "XPASS"
    return "FAIL" if problems else "PASS"
