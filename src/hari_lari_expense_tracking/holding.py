"""Transfers sent before their bills, kept off the books until the bills are in.

A transfer that arrives while a bill it may pay is still being asked about, or
whose caption lists bills nobody has sent yet, is held rather than filed (see
`plan.py`). Filing it as an expense of its own counted the batch twice, and
unpicking that once the bills came meant deleting the row again.

After every message, each held transfer is replayed from its stored reading,
which costs nothing:

- its bills are all on file: it settles them;
- it was held for a bill being asked about, and that bill was settled some
  other way: it is filed as its own expense, and the group is told so;
- its caption listed bills that have not come within `HOLD_LIMIT`: the group
  is asked about it;
- otherwise it stays held, and nothing is said.

A question already put about such a transfer is replayed too, so that bills
sent in answer to it settle it without anyone having to say so.
"""

import logging
from datetime import UTC, datetime

from . import trace
from .classifier import ClassificationResult
from .outcome import Outcome, message_from, stored_plan, stored_verdict
from .plan import HOLD_LIMIT, Waiting
from .pricing import Usage
from .schema import Action
from .store import MessageRecord
from .telegram import Message

log = logging.getLogger(__name__)


def _held_long_enough(record: MessageRecord, now: Message) -> bool:
    """By the group's own clock, so a replayed afternoon keeps its half hours."""
    if record.message_date and now.date:
        return now.date - record.message_date >= HOLD_LIMIT.total_seconds()
    return datetime.now(UTC) - record.received_at >= HOLD_LIMIT


class Holding:
    """Held transfers, replayed until they settle, are filed, or are asked about."""

    async def _release_held(self, now: Message) -> list[str]:
        """Replay every held transfer against the books as they now stand.

        Returns what was settled, for a confirmation to mention. A failure
        here is logged rather than raised: the message that set it off has
        already been handled, and the next one will try again.
        """
        if self._expenses is None:
            return []
        try:
            held = await self._log.held()
        except Exception:
            log.exception("could not read back the held transfers")
            return []
        questions = await self._open_questions()
        asked = [
            question
            for question in questions
            if (plan := stored_plan(question)) is not None and plan.stated
        ]
        if not held and not asked:
            return []

        bills_asked_about = {
            question.message_id for question in questions if question.is_about_a_bill
        }
        settled: list[str] = []
        for record in held:
            outcome = await self._release(record, now, bills_asked_about)
            if outcome is not None and outcome.action in (
                Action.SETTLED_MANY,
                Action.ENRICHED_EXPENSE,
            ):
                settled.append(outcome.detail)
        for question in asked:
            outcome = await self._replay(question)
            trace.note("replay", outcome.action.value, receipt=question.message_id)
            if outcome.action is Action.SETTLED_MANY:
                settled.append(outcome.detail)
        return settled

    async def _release(
        self, record: MessageRecord, now: Message, bills_asked_about: set[int]
    ) -> Outcome | None:
        plan = stored_plan(record)
        verdict = stored_verdict(record)
        if plan is None or plan.hold is None or verdict is None or verdict.expense is None:
            log.warning("held transfer %s has no plan or reading to replay", record.message_id)
            return None
        waiting = Waiting(
            bills=tuple(m for m in plan.hold.waits_for if m in bills_asked_about),
            held=True,
            expired=_held_long_enough(record, now),
        )
        transfer = message_from(record)
        outcome = await self._file_expense(
            transfer,
            ClassificationResult(verdict, Usage(self._model_name(), 0, 0, 0, 0)),
            record.photo_path,
            stated=tuple(plan.stated),
            waiting=waiting,
        )
        trace.note("release", outcome.action.value, transfer=record.message_id)
        if outcome.action is Action.CREATED_EXPENSE and plan.hold.waits_for:
            # Nothing was said when it was held, so its row appearing now,
            # long after the photo, needs a word of explanation.
            waited = (
                "the bill it might have paid was"
                if len(plan.hold.waits_for) == 1
                else "the bills it might have paid were"
            )
            await self._say_in_group(
                transfer,
                f"I held this transfer back while {waited} being asked about. That has "
                f"been settled without it, so I have filed it as its own expense: "
                f"{outcome.detail}. Reply to this transfer if that is wrong.",
            )
        return outcome
