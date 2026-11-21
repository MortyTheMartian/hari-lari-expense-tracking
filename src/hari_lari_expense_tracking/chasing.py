"""Questions nobody answers: reminded once, then handed to the owner.

A question used to drop out of sight thirty minutes after it was asked. Nothing
was said, the receipt stayed out of the books, and an answer typed an hour
later was told the question had "already been settled". Now every question
still waiting is looked at after each message and on a schedule (see
`ExpensePipeline.tick`):

- after `REMIND_AFTER` with no answer, the group is reminded once, under the
  receipt, with what the question asked for;
- at `OWNER_HOUR` the next morning, the owner is told, the group is told, and
  the receipt is parked, which releases a transfer held for it.

A parked receipt is not lost. A reply to it or to its question reopens it
(see `listening.py`), so an answer that comes late is still used.

Time is the group's clock where there is a message, so a replayed afternoon
keeps its half hours, and the wall clock on a schedule.
"""

import logging

from . import trace
from .classifier import ClassificationResult
from .dialogue import REMIND_AFTER, asked_at, owner_due, was_reminded
from .outcome import message_from, stored_plan, stored_verdict
from .pricing import Usage
from .schema import LOCAL_TZ, Action
from .sheets import telegram_message_url
from .store import MessageRecord

log = logging.getLogger(__name__)


def _unstop(sentence: str) -> str:
    return sentence.rstrip(" .")


class Chasing:
    """Reminders, then the owner, for questions left unanswered."""

    async def _chase(self) -> None:
        """Remind or park each question that has waited long enough. Never raises for one."""
        now = self._now()
        for record in await self._open_questions():
            since = asked_at(record)
            try:
                with trace.tracing(record.chat_id, record.message_id):
                    if now >= owner_due(since):
                        await self._park_unanswered(record)
                    elif not was_reminded(record) and now - since >= REMIND_AFTER:
                        await self._remind(record)
            except Exception:
                log.exception("could not chase the question about %s", record.message_id)

    def _kept(self, record: MessageRecord) -> ClassificationResult | None:
        verdict = stored_verdict(record)
        if verdict is None:
            return None
        return ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0))

    async def _remind(self, record: MessageRecord) -> None:
        """Put the question back in front of the group once, under the receipt.

        Recorded as the question again, with the reminder's own bubble as the
        thing to reply to and the question unchanged apart from being marked
        reminded: it is not another attempt, and the morning notice still
        counts from when it was first asked.
        """
        question = self._question_on(record)
        when = asked_at(record).astimezone(LOCAL_TZ).strftime("%H:%M")
        receipt = message_from(record)
        trace.route("chase")
        trace.note("remind", "reminded the group", asked_at=when, slot=question.slot.value)
        bubble = await self._say_in_group(
            receipt,
            f"Still waiting on this one, asked at {when}: {_unstop(record.detail)}.\n\n"
            f"{question.expects}",
        )
        await self._remember(
            receipt,
            Action.ASKED_HUMAN,
            record.detail,
            record.photo_path,
            result=self._kept(record),
            message_url=record.message_url,
            question_message_id=bubble,
            plan=stored_plan(record),
            question=question.reminded(),
        )

    async def _park_unanswered(self, record: MessageRecord) -> None:
        """Nobody answered by the next morning: tell the owner, and stop waiting."""
        question = self._question_on(record)
        since = asked_at(record).astimezone(LOCAL_TZ)
        when = since.strftime("%d %b %H:%M")
        receipt = message_from(record)
        trace.route("chase")
        trace.note("park", "nobody answered", asked_at=when)
        await self._say_in_group(
            receipt,
            f"Nobody has answered this since {when}, so I have left it out of the books and "
            "told the owner. Reply to this photo with the answer and I will still use it.",
        )
        verdict = stored_verdict(record)
        link = record.message_url or telegram_message_url(record.chat_id, record.message_id)
        await self._tell_owner(
            f"Unanswered since {when}, parked, nothing filed: message {record.message_id} "
            f"from {record.sender or 'someone'}.\n\n"
            f"Asked: {record.detail}\n"
            f"What I saw: {verdict.note if verdict is not None else '(no reading kept)'}\n"
            f"The sender wrote: {record.body or '(no caption)'}\n"
            f"{link}"
        )
        await self._remember(
            receipt,
            Action.PARKED,
            f"parked, unanswered since {when}: {record.detail}",
            record.photo_path,
            result=self._kept(record),
            message_url=record.message_url,
            plan=stored_plan(record),
            question=question,
        )
