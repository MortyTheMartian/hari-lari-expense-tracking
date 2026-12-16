"""Reading what a person wrote into a Brief, once, for every message with words.

Three times a keyword list threw away a perfectly clear answer, and a caption
was never read for what it claimed at all: it went to the classifier as a hint
and nothing could hold the photo to it afterwards. So every caption and every
typed message is now read by the model, with what it needs to read it well:
the questions still waiting and what each would be answered by, the message
it replies to, and the last few things said in the group, the bot's included.

What the model returns is then held to the text by the parsers in
`replies.py`. A figure that is not written in the message is dropped, and so
is a date, a count or an expense id the sender did not give, because the
model's one dangerous habit is helpfulness: a total carried over from the
question, a date inferred from a month. Each drop is kept as a doubt, which
goes into the trace beside the Brief.

Not everything needs the model. A one-word reply to one waiting question is
decided by the parser for nothing (see `listening.py`), and a message that is
plainly people talking to each other, with no question waiting, no reply
gesture, no figure and nothing about a receipt, is let go for nothing too.
"""

import logging
import re
from collections.abc import Awaitable
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Protocol

from openai import AsyncOpenAI

from .brief import Brief, Intent, Item, RefersTo, Relation, Role, SpeechAct
from .pricing import Usage
from .replies import find_amounts, find_date, parse_amount, without_dates

if TYPE_CHECKING:
    from .config import Settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class OpenQuestion:
    """One question still waiting, as the person would recognise it."""

    message_id: int
    about: str
    asked: str
    expects: str = ""
    amount_k_idr: int | None = None

    def described(self) -> str:
        lines = [f"Question about message {self.message_id}:"]
        lines.append(f"  the photo: {self.about}")
        if self.amount_k_idr is not None:
            lines.append(f"  read as: {self.amount_k_idr} thousand IDR")
        lines.append(f"  asked because: {self.asked}")
        if self.expects:
            lines.append(f"  the bot asked for: {self.expects}")
        return "\n".join(lines)


@dataclass(frozen=True)
class Conversation:
    """The message and everything the model is shown beside it."""

    said: str
    has_photo: bool
    sent_on: date
    sender: str = ""
    questions: tuple[OpenQuestion, ...] = ()
    replied_to: str = ""
    recent: tuple[str, ...] = ()
    # Ids the model may point at. Anything else it names was made up.
    known_ids: frozenset[int] = frozenset()
    is_reply: bool = False

    def as_text(self) -> str:
        lines = [
            "The message came with a photo, which you cannot see."
            if self.has_photo
            else "The message is typed text, with no photo.",
            f"It was sent on {self.sent_on.isoformat()}.",
            "",
        ]
        if self.questions:
            lines.append("Questions waiting:")
            lines += ["", *(f"{q.described()}\n" for q in self.questions)]
        else:
            lines += ["No questions are waiting.", ""]
        if self.replied_to:
            lines += [f"It is a reply to: {self.replied_to}", ""]
        elif self.is_reply:
            lines += ["It is a reply to a message the bot knows nothing about.", ""]
        else:
            lines += ["It is not a reply to anything.", ""]
        if self.recent:
            lines.append("Recent messages in the group, oldest first:")
            lines += [f"  {line}" for line in self.recent]
            lines.append("")
        lines.append(f"The message, from {self.sender or 'someone'}:")
        lines.append(self.said)
        return "\n".join(lines)


class ReadBy(StrEnum):
    MODEL = "model"
    PARSER = "parser"
    PREFILTER = "prefilter"
    # No model to ask, or it failed: the Brief says nothing and is not sure.
    FALLBACK = "fallback"


@dataclass(frozen=True)
class Reading:
    brief: Brief
    usage: Usage
    read_by: ReadBy
    doubts: tuple[str, ...] = field(default_factory=tuple)

    @property
    def charged(self) -> Usage | None:
        """What the reading cost, or None when it cost nothing.

        A model's reply that could not be parsed was still paid for.
        """
        usage = self.usage
        return usage if usage.input_tokens or usage.output_tokens else None

    def for_trace(self) -> dict[str, Any]:
        return {
            "read_by": self.read_by.value,
            **self.brief.model_dump(mode="json"),
            "doubts": list(self.doubts),
        }


class Understander(Protocol):
    """Reads one message, with the conversation it belongs to, into a Brief."""

    def __call__(self, conversation: Conversation) -> Awaitable[Reading]: ...


def _empty(speech_act: SpeechAct, note: str, confidence: float) -> Brief:
    return Brief(
        speech_act=speech_act,
        refers_to=RefersTo(message_id=None, expense_id=None, description=None),
        declared_count=None,
        items=[],
        stated_date=None,
        relation=Relation.UNSTATED,
        directives=[],
        intent=None,
        confidence=confidence,
        note=note,
    )


def cannot_tell(note: str, has_photo: bool) -> Brief:
    """A Brief that claims nothing and is sure of nothing.

    Never mistaken for agreement: text read this way is only acted on when it
    was plainly a reply to a question, and then the person is asked again.
    A photo is read as documents whatever its caption says, so all a caption
    loses here is what it would have told the later stages.
    """
    return _empty(SpeechAct.NEW_DOCUMENTS if has_photo else SpeechAct.CHATTER, note, 0.0)


def chatter(note: str) -> Brief:
    return _empty(SpeechAct.CHATTER, note, 1.0)


def plain_answer(intent: Intent, message_id: int, amount_idr: int | None, said: str) -> Brief:
    """A one-word answer the parser settled, in the same shape as the model's."""
    items = []
    if amount_idr is not None:
        items.append(
            Item(
                amount_idr=amount_idr,
                the_rest=False,
                count=1,
                vendor_hint=None,
                category_hint=None,
                role=Role.UNKNOWN,
            )
        )
    brief = _empty(SpeechAct.ANSWER, f"Read plainly: {said}", 1.0)
    return brief.model_copy(
        update={
            "refers_to": RefersTo(message_id=message_id, expense_id=None, description=None),
            "items": items,
            "intent": intent,
            "relation": Relation.ITS_OWN if intent is Intent.ITS_OWN_EXPENSE else Relation.UNSTATED,
        }
    )


# Words that make a message worth reading even with nothing waiting: it may be
# about a receipt, or answering one the bot has forgotten.
_ABOUT_RECEIPTS = re.compile(
    r"\b(bill|bills|nota|invoice|transfer|receipt|reim\w*|expense\w*|split|match\w*|"
    r"belong\w*|same|separate|duplicate|previous|total|paid|bayar|lunas|struk|kwitansi|"
    r"bukan|sendiri|sama|file|filed|row|photo|foto|question|wrong|salah|correct|betul|"
    r"ok|oke|okay|ya|yes|no|alone)\b",
    re.IGNORECASE,
)


def obviously_chatter(conversation: Conversation) -> bool:
    """People talking to each other, judged for nothing.

    Only when nothing could make it about a receipt: no question is waiting,
    it replies to nothing, it carries no photo, no figure and no word about
    bills or transfers. Anything less plain goes to the model, because the
    cost of a call is a fraction of a cent and the cost of dropping an answer
    is a receipt nobody files.
    """
    said = conversation.said
    if conversation.has_photo or conversation.questions or conversation.is_reply:
        return False
    if not re.search(r"[^\W_]", said):
        return True
    return not (re.search(r"\d", said) or _ABOUT_RECEIPTS.search(said))


_COUNT_WORDS = {
    1: ("one", "single", "satu", "sebuah"),
    2: ("two", "both", "dua", "pair"),
    3: ("three", "tiga"),
    4: ("four", "empat"),
    5: ("five", "lima"),
    6: ("six", "enam"),
    7: ("seven", "tujuh"),
    8: ("eight", "delapan"),
    9: ("nine", "sembilan"),
    10: ("ten", "sepuluh"),
}


def _count_written(said: str, count: int) -> bool:
    # "transfer receipt 2 nov 2026" states a day, not two documents.
    words = _COUNT_WORDS.get(count, ())
    pattern = rf"(?<![\d.,]){count}(?![\d.,]\d|\d)" + "".join(rf"|\b{word}\b" for word in words)
    return re.search(pattern, without_dates(said), re.IGNORECASE) is not None


_EXPENSE_ID = re.compile(r"exp_\d{8}_[0-9a-f]{6}", re.IGNORECASE)

_PROPORTION_WORDS = re.compile(
    r"\b(half|halves|halve|evenly|equal|equally|thirds?|quarters?|fifty[- ]fifty|"
    r"setengah|separuh|sepertiga|seperempat|rata|bagi\s+(dua|tiga|empat))\b|\d\s*%",
    re.IGNORECASE,
)
# "50-50", "60/40", "70:30", but not a date or a time: the two must make a whole.
_PROPORTION_PAIR = re.compile(r"(?<![\d.,])(\d{1,2})\s*[-/:]\s*(\d{1,2})(?![\d.,])")


def states_a_proportion(said: str) -> bool:
    """Whether the words divide something by parts of the whole rather than by figures."""
    if _PROPORTION_WORDS.search(said):
        return True
    return any(int(a) + int(b) == 100 for a, b in _PROPORTION_PAIR.findall(said))


def checked(brief: Brief, conversation: Conversation) -> tuple[Brief, list[str]]:
    """The Brief with every claim the sender did not make taken out.

    Figures are held to what `find_amounts` finds in the text, and an item
    left without one is dropped whole, because a shop or a share with no
    figure says nothing a reconciliation could check. A share given as a
    percent of the whole stays only if the words divide by proportion at all
    ("half half", "evenly", "60/40"); the arithmetic is `divide`'s. A date is the
    one `find_date` would vouch for, or none, by the same rule that a typed
    date outranks everything and so must never be a guess. A count stays only
    if it is written or is the number of figures listed, and an id only if
    it was written or shown.
    """
    said = conversation.said
    doubts: list[str] = []

    written = set(find_amounts(said))
    whole = parse_amount(said)
    if whole is not None:
        written.add(whole)
    proportional = states_a_proportion(said)
    items: list[Item] = []
    for item in brief.items:
        update: dict[str, Any] = {}
        amount, percent = item.amount_idr, item.percent
        if item.the_rest and amount is not None:
            doubts.append(f"dropped {amount:,} IDR given for the rest, which is worked out")
            amount = None
        elif amount is not None and amount not in written:
            doubts.append(f"dropped {amount:,} IDR, which is not written in the message")
            amount = None
            if percent is None:
                continue
        if percent is not None:
            if amount is not None or item.the_rest:
                # A figure written, or the rest, says more than a share of it.
                percent = None
            elif not proportional:
                doubts.append(f"dropped a share of {percent:g}%, which the message does not state")
                continue
        if amount is None and not item.the_rest and percent is None:
            continue
        if amount != item.amount_idr:
            update["amount_idr"] = amount
        if percent != item.percent:
            update["percent"] = percent
        if item.count < 1:
            update["count"] = 1
        items.append(item.model_copy(update=update) if update else item)

    day = find_date(said, conversation.sent_on)
    stated = day.isoformat() if day else None
    if brief.stated_date != stated:
        if brief.stated_date is not None:
            doubts.append(
                f"the model read the date as {brief.stated_date}; "
                f"{'the message says ' + stated if stated else 'no date is written plainly'}"
            )
        else:
            doubts.append(f"took the date {stated} written in the message")

    declared = brief.declared_count
    if declared is not None and not (
        _count_written(said, declared) or declared in (len(items), brief.bills_stated)
    ):
        doubts.append(f"dropped a count of {declared}, which the message does not state")
        declared = None

    refers_to = brief.refers_to
    if refers_to.message_id is not None and refers_to.message_id not in conversation.known_ids:
        doubts.append(f"dropped message {refers_to.message_id}, which it was never shown")
        refers_to = refers_to.model_copy(update={"message_id": None})
    if refers_to.expense_id is not None and refers_to.expense_id.lower() not in {
        found.lower() for found in _EXPENSE_ID.findall(said)
    }:
        doubts.append(f"dropped {refers_to.expense_id}, which is not written in the message")
        refers_to = refers_to.model_copy(update={"expense_id": None})

    return (
        brief.model_copy(
            update={
                "items": items,
                "stated_date": stated,
                "declared_count": declared,
                "refers_to": refers_to,
                "confidence": min(1.0, max(0.0, brief.confidence)),
            }
        ),
        doubts,
    )


INSTRUCTIONS = """\
You help run expense tracking for Hari Lari, a cafe in Bali. People in a Telegram group send
photos of bills and bank transfers, usually with a caption, and type messages about them.
The photos are read by another model; when that reading is doubtful the bot asks the group a
question. Your job is to read the words of one message, a caption or a typed message, and say
what the sender claimed. You never see the photo, so never describe it: record only what the
words say.

The people writing are busy, write in English and Indonesian, often in a hurry and rarely in
full sentences. Read for meaning, not for keywords. Indonesian you will meet: reim or reimburse
(paying someone back), nota or struk (a bill), lunas (paid), sisanya (the rest), tukang (a
builder), dapur (kitchen), bukan (no, not), sendiri (on its own), sama (the same), betul or
benar (right), rb or ribu (thousand), jt, juta or j (million).

You are given whether the message came with a photo, the questions still waiting and what each
asked for, the message it replies to, the last few messages in the group (the bot's included,
each with its id), and the message itself.

## speech_act

- "new_documents": the message introduces documents. A caption on a photo is this almost
  always: it describes the photo it is on, even while questions are waiting about other photos.
  "Gardening" sent with a photo while a question about kitchen bills is open is a new document,
  not an answer. An /expense command is this too. Typed text without a photo is not new
  documents: a text giving a figure for, or a fact about, a receipt already sent ("297k, the
  expense belongs to the transfer receipt") is an answer or a correction.
- "answer": typed text answering one of the bot's waiting questions. Replying to the question
  is the strongest sign. Repeating a figure, a shop or a date from it is another. With one
  question waiting, a short "ok", "same expense" or "alone" is an answer to it.
- "correction": it says a receipt already filed is wrong, usually by replying to that receipt.
- "instruction": it tells the bot to do something about receipts without answering a waiting
  question ("Match to expense exp_20261107_3e8033").
- "chatter": people talking to each other ("who paid for this one?", "the delivery is here",
  "I'll send the rest later"), and remarks to the bot that ask for nothing ("well done").

When a message plausibly speaks to the bot but you cannot tell what it means, use "answer" with
intent "unclear" rather than "chatter": the person is then asked again and can say more.

## refers_to

`message_id` is the earlier message this is about, and only ever an id you were shown: the
receipt a question was asked about, the receipt it replies to, or the message it points back to
("bill for the previous transfer" points to the most recent transfer in the recent messages).
A caption pointing back like that still has `speech_act` "new_documents". Leave it null when
it is not clear; when several questions are waiting and nothing distinguishes them, it is not
clear. `expense_id` only when one is written in the message. `description` is how they referred
to it, in their words.

## items

Every figure the sender wrote, in the order written, one item each, in whole rupiah: "286k" is
286000, "59.2k" is 59200, "59,200" is 59200, "2,5jt" is 2500000, "3.5j" is 3500000. A year,
a quantity, a weight, a time of day, a date or an expense id is not a figure. Never add a figure
that is not written in this message: not from the question, not from earlier messages, and not
by adding figures up. A shop or a purpose named without a figure ("Eggs", "Salary construction
workers") is not an item; leave items empty when no figure is written. The one exception is a
payment divided by parts of the whole rather than by figures (see `percent`).

- `count`: how many bills that one figure is the total of, normally 1. "Three building materials
  bills: total 372,000" is one item of 372000 with count 3; "three bills: 286k, 30k and 56k" is
  three items of count 1.
- `role`: "bill" for what was bought or is owed, "transfer" for money sent. On a transfer's
  caption, figures naming the bills it paid ("Laundry bill 59,200") are bills, and so is a
  figure given as their total.
- `vendor_hint`: the shop or person named for that figure; `category_hint`: what it was for, in
  the sender's words ("building materials", "laundry", "the kitchen worker").
- `the_rest`: true only for a share described as the rest, sisanya or what is left, which then
  has a null amount. At most one item may be the rest.
- `percent`: for a payment divided by parts of the whole, one item per share with a null amount
  and that share in percent, never a figure you worked out. "Salary split half half kitchen
  worker and construction worker" is two items of 50, for the kitchen worker and the
  construction worker; "50-50", "split evenly", "sama rata" and "bagi dua" are the same.
  "Evenly between the three of them" is three items of 33.33; "60/40 kitchen and builder" is 60
  and 40; "half for the cook, the rest dapur" is 50 and then the rest. Null for every other
  item.

## declared_count, stated_date, relation, directives

- `declared_count`: how many documents the sender says the photo holds ("four bills" is 4).
  Null when they do not say. A transfer paying four bills is one document.
- `stated_date`: a calendar date written in the message, as YYYY-MM-DD. A month alone
  ("Oktober invoice") is not a date. Null when none is written.
- `relation`: "reimburses_these" when a transfer pays bills the message lists or points to
  ("reim kitchen ingredients", "reimbursement for the previous six expenses");
  "settles_previous" when this completes an expense sent earlier ("bill for the previous
  transfer", "transfer receipt for the sticker invoice"); "its_own" when it is said to be a
  separate or new expense ("alone", "this is a separate expense"); otherwise "unstated".
- `directives`: what they told the bot to do. "Create four expenses" is file_separately with
  count 4; "do not split it up" is keep_whole; "split as provided in my message" is
  split_as_listed; anything else is other. Empty when there are none.

## intent

For an answer, a correction or an instruction; null for new documents and chatter. An
instruction to match a receipt to an expense agrees with that match. What the answer can
sensibly mean follows from what was asked, which "asked because" and "the bot asked for" give
you in full: a question about a total nobody could read is answered with the total; a question
about whether two rows are halves of one expense is answered yes or no, and a figure in that
answer is unlikely to be a correction.

- "agrees": they accept what was put to them. "ok", "ya", "betul", "same expense", "they belong
  together", "yes it's the reimbursement", "create four expenses" said of what was proposed.
  Accepting a match while explaining a small difference is agreeing, and the figure is not a
  correction: "accept as 982k total due to roundup" accepts that the transfer paid bills that
  add up to 982k. Naming a different expense or transfer than the one proposed is not
  agreeing: "the transfer exp_20261216_429c08 was a bulk reimbursement for all these", said to a
  question proposing another row, is "corrects_the_reading" with relation "reimburses_these"
  and that id in `refers_to`.
- "its_own_expense": a transfer the bot suspected was reimbursing a bill is its own expense.
  "separate", "sendiri", "alone", "no, that one was paid directly".
- "not_an_expense": the photo should not be in the books. "not an expense", "bukan", "ignore
  this", "that was just a price list".
- "corrects_the_reading": they say what the document actually says: the total, the shop, what
  was bought. "260k", "it was 2.5jt", "the Restoware bill is 260k for a kitchen knife". Saying
  the photo holds several bills, with a figure for each ("these are four bills: 286k, 30k, 56k
  and a laundry bill of 59.2k"), corrects the reading too, with `declared_count` set.
- "splits_the_expense": one payment covered more than one kind of expense and they say how to
  divide it: "4jt for the kitchen worker, 3jt for the builder", "2 juta tukang, sisanya dapur",
  "half half kitchen and builder". One item per share, two at the least. A list of figures each
  naming a shop or a bill ("260k Restoware, 99k toko 39, 136k dapur Prima") given for a transfer
  is NOT a split: it says which bills the transfer paid, so it is "agrees" with relation
  "reimburses_these". A split divides
  one payment by what it was for, not by whose bill, and several bills in one photo are
  several documents, not one payment to divide.
- "unclear": it could mean more than one of these, or answers something that was not asked.

## confidence and note

`confidence` is how sure you are of the reading, from 0.0 to 1.0. Be honest: a one-word reply
with one question waiting is clear; the same reply with three waiting is not. Below 0.75 an
answer is put back to the person, which is right when you cannot tell, because a wrong amount
filed quietly is worse than one more message. `note` is one short sentence saying what you
understood or, when unclear, exactly what you still need to know, phrased so it can be read out
to the group.\
"""


class OpenAIUnderstander:
    """Reads a message into a Brief, with the conversation it belongs to."""

    def __init__(
        self,
        api_key: str,
        model: str,
        reasoning_effort: str = "low",
        max_output_tokens: int = 4_000,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self._client = client or AsyncOpenAI(api_key=api_key)
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._max_output_tokens = max_output_tokens

    async def __call__(self, conversation: Conversation) -> Reading:
        """Always returns a reading. One it could not make claims nothing."""
        try:
            return await self._attempt(conversation)
        except Exception as exc:
            log.exception("could not understand %r", conversation.said)
            return self._cannot_tell(conversation, f"The message could not be read: {exc}")

    async def _attempt(self, conversation: Conversation) -> Reading:
        response = await self._client.responses.parse(
            model=self._model,
            instructions=INSTRUCTIONS,
            input=[{"role": "user", "content": conversation.as_text()}],
            text_format=Brief,
            reasoning={"effort": self._reasoning_effort},
            max_output_tokens=self._max_output_tokens,
        )
        parsed = response.output_parsed
        usage = self._usage(response)
        if parsed is None:
            return self._cannot_tell(conversation, "The message could not be read.", usage)

        brief, doubts = checked(parsed, conversation)
        log.info(
            "understood as %s/%s (%.2f), %d doubts: %s",
            brief.speech_act.value,
            brief.intent.value if brief.intent else "-",
            brief.confidence,
            len(doubts),
            usage.summary(),
        )
        return Reading(brief, usage, ReadBy.MODEL, tuple(doubts))

    def _cannot_tell(
        self, conversation: Conversation, why: str, usage: Usage | None = None
    ) -> Reading:
        return Reading(
            cannot_tell(why, conversation.has_photo),
            usage or Usage(self._model, 0, 0, 0, 0),
            ReadBy.FALLBACK,
        )

    def _usage(self, response: object) -> Usage:
        raw = getattr(response, "usage", None)
        if raw is None:
            return Usage(self._model, 0, 0, 0, 0)
        input_details = getattr(raw, "input_tokens_details", None)
        output_details = getattr(raw, "output_tokens_details", None)
        return Usage(
            model=self._model,
            input_tokens=getattr(raw, "input_tokens", 0) or 0,
            cached_input_tokens=getattr(input_details, "cached_tokens", 0) or 0,
            output_tokens=getattr(raw, "output_tokens", 0) or 0,
            reasoning_tokens=getattr(output_details, "reasoning_tokens", 0) or 0,
        )


def build_understander(settings: "Settings") -> OpenAIUnderstander | None:
    """None when no API key is set, which leaves the parser to cope alone."""
    if not settings.openai_api_key:
        return None
    return OpenAIUnderstander(
        api_key=settings.openai_api_key,
        model=settings.openai_model,
        # Reading a sentence is not the work that reading a creased invoice is,
        # and a long think here would only delay the answer in the group.
        reasoning_effort="low",
    )
