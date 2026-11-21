"""What a message came to, and the pieces every stage of the pipeline shares."""

import logging
from collections.abc import Awaitable
from dataclasses import dataclass
from typing import Protocol

from pydantic import ValidationError

from .classifier import ClassificationResult
from .plan import Plan
from .schema import (
    Action,
    Classification,
    ExpenseRecord,
)
from .store import MessageRecord
from .telegram import Chat, Message, PhotoSize

log = logging.getLogger(__name__)


def stored_verdict(asked: MessageRecord) -> Classification | None:
    """The reading kept with the question, so an answer costs no tokens.

    The whole classification is logged, which means a correction is a matter of
    replacing one field and running the rest of the pipeline again rather than
    showing the photo to the model a second time.
    """
    if not asked.classification:
        return None
    try:
        return Classification.model_validate(asked.classification)
    except ValidationError:
        log.warning("the reading stored for message %s no longer parses", asked.message_id)
        return None


def stored_plan(record: MessageRecord) -> Plan | None:
    """The plan kept with a record: what was filed, or what a question proposed."""
    if not record.plan:
        return None
    try:
        return Plan.model_validate(record.plan)
    except ValidationError:
        log.warning("the plan stored for message %s no longer parses", record.message_id)
        return None


def message_from(record: MessageRecord) -> Message:
    """The receipt a question was about, rebuilt from the log.

    An answer arrives as its own message, but the row belongs to the photo, so
    that is the message the rest of the pipeline has to see.

    Dated by the photo's own arrival rather than by now, because a bill with
    no date of its own is dated by the day it reached the group: answering on Friday
    about Tuesday's receipt must not file it under Friday, which would put it
    outside the window of the transfer reimbursing it.
    """
    # The photo is carried too, so that logging the rebuilt receipt again keeps
    # the file_id: a record written for an answer replaces the question's, and
    # one that forgot the photo would leave the next correction nothing to fetch.
    photo = [PhotoSize(file_id=record.file_id, file_unique_id="")] if record.file_id else []
    return Message(
        message_id=record.message_id,
        date=record.message_date or int(record.received_at.timestamp()),
        chat=Chat(id=record.chat_id),
        caption=record.body,
        photo=photo,
    )


def evidence_held(expense: ExpenseRecord) -> str:
    """What we already have for an expense, for the question text."""
    if expense.bill_sent and expense.transfer_sent:
        return "bill and transfer"
    if expense.bill_sent:
        return "bill only"
    return "transfer only"


class Classifier(Protocol):
    """Reads one photo. `neighbours` and `expected` are passed only when they say something."""

    def __call__(
        self, image: bytes | None, caption: str, neighbours: str = "", expected: str = ""
    ) -> Awaitable[ClassificationResult]: ...


@dataclass(frozen=True)
class Outcome:
    action: Action
    detail: str

    def __str__(self) -> str:
        return f"{self.action.value}: {self.detail}" if self.detail else self.action.value
