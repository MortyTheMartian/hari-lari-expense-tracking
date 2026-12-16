"""Hearing a message out before deciding what to do with it.

Everything the pipeline used to work out separately, in whichever branch first
needed it, is worked out here once: which questions are waiting, which one a
reply gesture points at, whether it replies to a receipt already filed, and
what the words claim. The route is then chosen from the Brief rather than from
whether a photo happens to be attached.

The cheap readings come first. A one-word answer the parser can route is
settled for nothing, and so is a message that is plainly people talking among
themselves. Only what is left goes to the model.
"""

import logging
import re
from dataclasses import dataclass

from . import trace
from .brief import Brief, Intent
from .dialogue import stored_question
from .outcome import stored_verdict
from .pricing import Usage
from .replies import Answer, Reply, parse_reply
from .reporting import what_to_reply
from .schema import Action
from .store import MessageRecord
from .telegram import Message
from .understand import (
    Conversation,
    OpenQuestion,
    ReadBy,
    Reading,
    cannot_tell,
    chatter,
    obviously_chatter,
    plain_answer,
)

log = logging.getLogger(__name__)

# How much of the group's recent history the model is shown: enough to cover
# a batch sent one photo at a time with the bot's questions in between.
RECENT_MESSAGES = 8

# How many of the people's messages back a question stays in view for text that
# replies to nothing. "This is a separate expense" typed after four more photos
# is about one of them, not about the transfer asked about before them, and
# taking it for the one open question once filed a 1,086 k payment on its own.
IN_VIEW = 4

_REPLIED_TO = re.compile(r"reply to (\d+)")


def replied_to_id(record: MessageRecord) -> int | None:
    """The message a bot record says it replied to."""
    found = _REPLIED_TO.search(record.detail)
    return int(found.group(1)) if found else None


@dataclass(frozen=True)
class Heard:
    """A message, read, with what it was read against."""

    reading: Reading
    # The questions waiting, with a filed receipt the message replies to first.
    questions: list[MessageRecord]
    targeted: MessageRecord | None
    # The waiting question a reply gesture points at.
    hinted: MessageRecord | None
    # The receipt behind a question bubble the message replies to, open or settled.
    asked_as: MessageRecord | None
    # Questions still open but out of view of text that replies to nothing.
    set_aside: tuple[MessageRecord, ...] = ()

    @property
    def brief(self) -> Brief:
        return self.reading.brief


def plainly(reply: Reply) -> Intent | None:
    """What the parser can tell on its own, free and instantly.

    Only the unmistakable short answers. Anything that reads as prose is left
    to the model, which is the whole reason this is not a keyword list.
    """
    if reply.answer is Answer.CONFIRM:
        return Intent.AGREES
    if reply.answer is Answer.ALONE:
        return Intent.ITS_OWN_EXPENSE
    if reply.answer is Answer.REJECT:
        return Intent.NOT_AN_EXPENSE
    if reply.answer is Answer.AMOUNT:
        return Intent.CORRECTS_THE_READING
    return None


def question_answered(
    reply: Reply, hinted: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """Which open question an answer is about, or None when it is unclear.

    An amount always describes a bill. A transfer's total is machine-printed on
    a bank screenshot and is never the thing in doubt, and the question raised
    about a transfer asks for the total of the bill that is missing from its
    batch. So a figure is taken to that bill even when it was typed under the
    transfer, which is what previously turned a 980 k transfer into a 260 k one.
    """
    if reply.amount_idr is not None or reply.candidates:
        bill = the_bill_among(hinted, questions)
        if bill is not None:
            return bill
        if hinted is not None and not any(q.is_about_a_bill for q in questions):
            # Nothing but transfers are open, so the figure is this one's own.
            return hinted
        return None

    if hinted is not None:
        return hinted
    return questions[0] if len(questions) == 1 else None


def the_bill_among(
    preferred: MessageRecord | None, questions: list[MessageRecord]
) -> MessageRecord | None:
    """The bill question a figure belongs to, if there is no doubt which.

    A transfer's total is machine-printed on a bank screenshot and is never the
    thing in doubt, and the question raised about one asks for the total of the
    bill missing from its batch. So a figure goes to the bill even when it was
    typed under the transfer, which is what turned a 980 k transfer into a
    260 k one.
    """
    if preferred is not None and preferred.is_about_a_bill:
        return preferred
    bills = [question for question in questions if question.is_about_a_bill]
    return bills[0] if len(bills) == 1 else None


def describe_question(question: MessageRecord) -> OpenQuestion:
    """One waiting question, as it was put to the group.

    Nothing is worked out again here. The reason a question was asked already
    names everything an answer could be about, including the row a merge was
    proposed with and both of its dates, so re-deriving that would only risk
    saying something different from what the group was actually asked.
    """
    verdict = stored_verdict(question)
    expense = verdict.expense if verdict is not None else None
    kept = stored_question(question)
    if kept is not None:
        expects = kept.expects
    else:
        expects = what_to_reply(verdict) if verdict is not None else ""
    return OpenQuestion(
        message_id=question.message_id,
        about=question.summary,
        asked=question.detail,
        expects=expects,
        amount_k_idr=int(expense.amount / 1000) if expense and expense.amount else None,
    )


def in_view(
    questions: list[MessageRecord], history: list[MessageRecord]
) -> tuple[list[MessageRecord], list[MessageRecord]]:
    """The questions a message that replies to nothing can be about, and the rest.

    In view means the receipt, or something the bot said about it (the question
    or its reminder), is among the last `IN_VIEW` messages the people sent,
    counted in the log's own order so the bot's replies do not use up the reach.
    """
    seen: set[int] = set()
    people = 0
    for record in reversed(history):
        if record.action is Action.BOT_SAID:
            seen |= {int(found) for found in _REPLIED_TO.findall(record.detail)}
            continue
        if people == IN_VIEW:
            break
        people += 1
        seen.add(record.message_id)
    near = [question for question in questions if question.message_id in seen]
    return near, [question for question in questions if question.message_id not in seen]


def _clip(text: str, width: int) -> str:
    one_line = " ".join(text.split())
    return one_line if len(one_line) <= width else one_line[: width - 1] + "…"


def recent_line(record: MessageRecord) -> str:
    """One line of history, saying who said what and what came of it."""
    if record.action is Action.BOT_SAID:
        return f'#{record.message_id} the bot, in {record.detail}: "{_clip(record.body, 200)}"'
    kind = "photo" if record.has_photo else "text"
    said = f' "{_clip(record.body, 160)}"' if record.body else ""
    return (
        f"#{record.message_id} {record.sender or 'someone'} [{kind}]{said} "
        f"-> {record.action.value}: {_clip(record.detail, 140)}"
    )


class Listening:
    """Who a message is for and what it says, before anything acts on it."""

    async def _hear(self, message: Message) -> Heard | None:
        """None for a message with no words, which leaves nothing to read."""
        if not message.body:
            return None
        has_photo = message.largest_photo is not None
        questions = await self._open_questions()
        history = await self._history(message)
        targeted = hinted = asked_as = None
        set_aside: list[MessageRecord] = []
        if not has_photo and message.reply_to_message is None:
            questions, set_aside = in_view(questions, history)
            if set_aside:
                trace.note(
                    "out_of_view",
                    "not a reply, so older questions set aside",
                    questions=[question.message_id for question in set_aside],
                )
        elif not has_photo:
            # A photo is a new document whatever it replies to, so only typed
            # text can be pointing at a receipt to answer or correct it.
            targeted = await self._filed_receipt_replied_to(message, questions)
            if targeted is not None:
                questions = [targeted, *questions]
            asked_as = await self._asked_as(message)
            reopened = await self._parked_replied_to(message, asked_as)
            if reopened is not None:
                questions = [reopened, *questions]
            # A reply that led to a filed receipt by way of something the bot
            # said is as clear about which receipt is meant as one to the photo.
            hinted = await self._question_replied_to(message, questions, asked_as) or targeted

        conversation = await self._conversation(message, history, questions, targeted, asked_as)
        reading = await self._read(message, conversation, questions, hinted)
        trace.brief(reading.for_trace())
        return Heard(reading, questions, targeted, hinted, asked_as, tuple(set_aside))

    async def _read(
        self,
        message: Message,
        conversation: Conversation,
        questions: list[MessageRecord],
        hinted: MessageRecord | None,
    ) -> Reading:
        free = Usage(self._model_name(), 0, 0, 0, 0)
        if not conversation.has_photo:
            reply = parse_reply(message.body)
            settled = plainly(reply)
            if settled is not None and not reply.needs_reading:
                # Still by the rule that a figure describes a bill, so a total
                # typed under a transfer corrects the bill missing from its batch.
                routed = question_answered(reply, hinted, questions)
                if routed is not None:
                    brief = plain_answer(settled, routed.message_id, reply.amount_idr, reply.said)
                    return Reading(brief, free, ReadBy.PARSER)
        if obviously_chatter(conversation):
            return Reading(chatter("Nothing here is about a receipt."), free, ReadBy.PREFILTER)
        if self._understander is None:
            return Reading(
                cannot_tell("There is no model to read this.", conversation.has_photo),
                free,
                ReadBy.FALLBACK,
            )
        return await self._understander(conversation)

    async def _history(self, message: Message) -> list[MessageRecord]:
        """The last few messages before this one, the bot's own included, oldest first."""
        try:
            history = await self._log.recent(message.chat.id, RECENT_MESSAGES + 1)
        except Exception:
            log.exception("could not read back the recent messages")
            return []
        history = [record for record in history if record.message_id != message.message_id]
        return history[-RECENT_MESSAGES:]

    async def _conversation(
        self,
        message: Message,
        history: list[MessageRecord],
        questions: list[MessageRecord],
        targeted: MessageRecord | None,
        asked_as: MessageRecord | None,
    ) -> Conversation:
        known = {question.message_id for question in questions}
        known |= {record.message_id for record in history}
        known |= {
            int(found)
            for record in history
            if record.action is Action.BOT_SAID
            for found in _REPLIED_TO.findall(record.detail)
        }
        replied_to = ""
        reply = message.reply_to_message
        if reply is not None:
            known.add(reply.message_id)
            replied_to = await self._replied_to(message, questions, targeted, asked_as)
        if asked_as is not None:
            known.add(asked_as.message_id)

        return Conversation(
            said=message.body,
            has_photo=message.largest_photo is not None,
            sent_on=message.received_on,
            sender=message.sender_label,
            questions=tuple(describe_question(question) for question in questions),
            replied_to=replied_to,
            recent=tuple(recent_line(record) for record in history),
            known_ids=frozenset(known),
            is_reply=reply is not None,
        )

    async def _replied_to(
        self,
        message: Message,
        questions: list[MessageRecord],
        targeted: MessageRecord | None,
        asked_as: MessageRecord | None,
    ) -> str:
        """What the message replies to, said the way the model can use it."""
        reply = message.reply_to_message
        assert reply is not None
        if asked_as is not None:
            waiting = any(question.key == asked_as.key for question in questions)
            state = "still waiting" if waiting else "already settled"
            if targeted is not None and targeted.key == asked_as.key:
                state = f"since settled and filed: {_clip(targeted.detail, 200)}"
            words = f': "{_clip(reply.body, 300)}"' if reply.body else ""
            return f"the bot's question about message {asked_as.message_id} ({state}){words}"
        if targeted is not None:
            return (
                f"message {targeted.message_id}, a receipt already filed "
                f"({_clip(targeted.detail, 200)})"
            )
        waiting = next((q for q in questions if q.message_id == reply.message_id), None)
        if waiting is not None:
            return f"message {reply.message_id}, the receipt the bot is asking about"
        try:
            record = await self._log.latest_for(message.chat.id, reply.message_id)
        except Exception:
            log.exception("could not look up message %s", reply.message_id)
            record = None
        if record is not None:
            return f"message {recent_line(record)}"
        if reply.body:
            return f'message {reply.message_id}: "{_clip(reply.body, 300)}"'
        return ""
